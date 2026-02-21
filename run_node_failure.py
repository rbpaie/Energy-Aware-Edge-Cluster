#!/usr/bin/env python3
"""
Node failure simulation — kills the inference node mid-run and
watches how the scheduler handles it (503s → recovery when node restarts).

Timeline:
  0–30s  : Normal load
  30s    : Inference node killed  (simulates hardware failure)
  30–60s : Requests fail with 502/503
  60s    : Inference node restarted  (simulates recovery)
  60–90s : Normal load resumes

Run from repo root:
    python3 run_node_failure.py
"""

import subprocess, sys, os, time, json, urllib.request, shutil, csv, threading
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
PY   = os.path.join(VENV, "bin", "python3")
PIP  = os.path.join(VENV, "bin", "pip")

SCHEDULER_PORT  = 8000
INFERENCE_PORT  = 8080
PROMETHEUS_PORT = 9090
RESULTS_DIR     = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def banner(msg): print(f"\n{'='*60}\n  {msg}\n{'='*60}", flush=True)
def run(cmd, **kw): return subprocess.run(cmd, check=True, **kw)
def popen(cmd, **kw):
    return subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, **kw)
def wait_for_port(port, timeout=30, label=""):
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("localhost", port), timeout=1): return True
        except OSError: pass
        time.sleep(0.5)
    return False

def start_inference():
    p = popen([PY, os.path.join(ROOT, "sim", "mock_inference.py")],
              env={**os.environ, "PORT": str(INFERENCE_PORT)})
    wait_for_port(INFERENCE_PORT, label="inference")
    return p

def send_request(model, t_elapsed):
    import uuid
    task = {"task_id": str(uuid.uuid4()), "model": model, "payload": {}}
    req  = urllib.request.Request(
        f"http://localhost:{SCHEDULER_PORT}/infer",
        data=json.dumps(task).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    t0 = time.time()
    try:
        res = json.loads(urllib.request.urlopen(req, timeout=5).read())
        ms  = round((time.time() - t0) * 1000, 1)
        return {"t": t_elapsed, "ok": True,  "node": res.get("node","?"),
                "rtt_ms": ms, "E_hat": round(res["metrics"]["E_hat"],3)}
    except Exception as e:
        return {"t": t_elapsed, "ok": False, "error": str(e)[:80]}

# ── Setup ─────────────────────────────────────────────────────────────────────
banner("Setup")
if not os.path.exists(PY):
    run([sys.executable, "-m", "venv", VENV])
run([PIP, "install", "-q", "fastapi", "uvicorn[standard]",
     "requests", "pyyaml", "pydantic", "numpy", "scikit-learn"])

run([PY, "-c", f"""
import pickle, numpy as np
from sklearn.linear_model import LinearRegression
X = np.random.rand(500,5)*[100,85,10,1800,6]
y = 0.3*X[:,0]+0.1*X[:,1]+0.05*X[:,2]-0.001*X[:,3]+0.8*X[:,4]
m = LinearRegression().fit(X,y)
with open(r"{ROOT}/scheduler/energy_model.pkl","wb") as f: pickle.dump(m,f)
print("  \\u2713 energy_model.pkl ready")
"""])

cfg_path = os.path.join(ROOT, "scheduler", "config.yaml")
cfg_bak  = cfg_path + ".bak"
shutil.copy(cfg_path, cfg_bak)
run([PY, "-c", f"""
import yaml
with open(r"{cfg_path}") as f: cfg = yaml.safe_load(f)
cfg["prometheus"]["url"] = "http://localhost:{PROMETHEUS_PORT}"
for node in cfg["nodes"]: node["url"] = "http://localhost:{INFERENCE_PORT}/infer"
with open(r"{cfg_path}","w") as f: yaml.dump(cfg,f)
print("  \\u2713 config.yaml patched")
"""])

# ── Start services ────────────────────────────────────────────────────────────
banner("Starting services")
p_prom = popen([PY, os.path.join(ROOT, "sim", "mock_prometheus.py")])
wait_for_port(PROMETHEUS_PORT); print(f"  ✓ Prometheus  :{PROMETHEUS_PORT}", flush=True)

p_infer = start_inference()
print(f"  ✓ Inference   :{INFERENCE_PORT}", flush=True)

sched_dir = os.path.join(ROOT, "scheduler")
p_sched = popen(
    [PY, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", str(SCHEDULER_PORT)],
    cwd=sched_dir, env={**os.environ, "PYTHONPATH": sched_dir}
)
if not wait_for_port(SCHEDULER_PORT, timeout=20):
    print(p_sched.stdout.read().decode(errors="replace")); sys.exit(1)
print(f"  ✓ Scheduler   :{SCHEDULER_PORT}", flush=True)

# ── Failure simulation ────────────────────────────────────────────────────────
banner("Node Failure Simulation  |  total=90s  failure@30s  recovery@60s")
MODELS    = ["mobilenet_v3", "distilbert"]
results   = []
start     = time.time()

def continuous_load():
    i = 0
    while time.time() - start < 90:
        t = round(time.time() - start, 1)
        r = send_request(MODELS[i % 2], t)
        results.append(r)
        status = "✓" if r["ok"] else "✗"
        detail = (f"node={r['node']:6s}  Ê={r['E_hat']:.2f}J  {r['rtt_ms']:.0f}ms"
                  if r["ok"] else r.get("error",""))
        print(f"  t={t:5.1f}s  [{status}]  {detail}", flush=True)
        i += 1
        time.sleep(0.5)

load_thread = threading.Thread(target=continuous_load, daemon=True)
load_thread.start()

# Kill inference at t=30s
time.sleep(30)
banner("t=30s — Killing inference node (simulating hardware failure)")
p_infer.terminate()
try: p_infer.wait(timeout=3)
except: p_infer.kill()
print("  ✗ Inference node DOWN", flush=True)

# Restart at t=60s
time.sleep(30)
banner("t=60s — Restarting inference node (simulating recovery)")
p_infer = start_inference()
print(f"  ✓ Inference node back UP on :{INFERENCE_PORT}", flush=True)

# Wait for test to finish
load_thread.join()

# ── Summary ───────────────────────────────────────────────────────────────────
banner("Results by Phase")

def phase_stats(label, lo, hi):
    rows = [r for r in results if lo <= r["t"] < hi]
    ok   = [r for r in rows if r["ok"]]
    print(f"  {label:30s}  total={len(rows):3d}  ok={len(ok):3d}  "
          f"fail={len(rows)-len(ok):3d}  "
          f"success%={100*len(ok)//max(len(rows),1):3d}%")

phase_stats("Phase 1: Normal (0–30s)",        0,  30)
phase_stats("Phase 2: Node DOWN (30–60s)",    30,  60)
phase_stats("Phase 3: Recovery (60–90s)",     60,  90)

# CSV
ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_out = os.path.join(RESULTS_DIR, f"node_failure_{ts}.csv")
with open(csv_out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["t","ok","node","rtt_ms","E_hat","error"],
                       extrasaction="ignore")
    w.writeheader(); w.writerows(results)
print(f"\n  ✓ Results saved → results/node_failure_{ts}.csv")

# ── Cleanup ───────────────────────────────────────────────────────────────────
banner("Shutting down")
for proc, name in [(p_sched,"scheduler"),(p_infer,"inference"),(p_prom,"prometheus")]:
    try: proc.terminate(); proc.wait(timeout=5)
    except: pass
    print(f"  ✓ {name} stopped", flush=True)

shutil.copy(cfg_bak, cfg_path); os.remove(cfg_bak)
print("  ✓ config.yaml restored\n  Node failure simulation complete.\n", flush=True)
