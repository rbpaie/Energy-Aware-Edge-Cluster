#!/usr/bin/env python3
"""
End-to-end local simulation of the Energy-Aware Edge Scheduler.

  1. Installs Python dependencies into a local venv
  2. Trains a dummy energy model and saves energy_model.pkl
  3. Patches scheduler/config.yaml to point at mock servers
  4. Starts mock Prometheus  (port 9090)
  5. Starts mock Inference   (port 8080)
  6. Starts the Scheduler    (port 8000)
  7. Fires N test inference requests  (default 50, set with --requests N)
  8. Prints a results summary and saves results/run_results.csv
  9. Shuts everything down cleanly

Run from the repo root:
    python3 run_e2e_local.py
    python3 run_e2e_local.py --requests 100
"""

import subprocess, sys, os, time, json, urllib.request, shutil, csv, argparse
from datetime import datetime

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--requests", type=int, default=50,
                    help="Number of inference requests to fire (default: 50)")
args = parser.parse_args()
N_REQUESTS = args.requests

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
PY   = os.path.join(VENV, "bin", "python3")
PIP  = os.path.join(VENV, "bin", "pip")

SCHEDULER_PORT  = 8000
INFERENCE_PORT  = 8080
PROMETHEUS_PORT = 9090

RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── helpers ───────────────────────────────────────────────────────────────────

def banner(msg):
    print(f"\n{'='*60}\n  {msg}\n{'='*60}", flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)

def popen(cmd, **kw):
    return subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, **kw)

def wait_for_port(port, timeout=30, label="service"):
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("localhost", port), timeout=1):
                return True
        except OSError:
            pass
        time.sleep(0.5)
    print(f"  [!] {label} on :{port} did not start in {timeout}s", flush=True)
    return False

def send_request(model, i):
    import uuid
    task = {"task_id": str(uuid.uuid4()), "model": model, "payload": {"img": "dummy"}}
    req  = urllib.request.Request(
        f"http://localhost:{SCHEDULER_PORT}/infer",
        data=json.dumps(task).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    t0  = time.time()
    res = json.loads(urllib.request.urlopen(req, timeout=15).read())
    ms  = round((time.time() - t0) * 1000, 1)
    return res, ms

# ── Step 1 – venv & deps ─────────────────────────────────────────────────────

banner("Step 1 — Setting up Python environment")
if not os.path.exists(PY):
    print("  Creating .venv ...", flush=True)
    run([sys.executable, "-m", "venv", VENV])

print("  Installing dependencies ...", flush=True)
run([PIP, "install", "-q",
     "fastapi", "uvicorn[standard]", "requests",
     "pyyaml", "pydantic", "numpy", "scikit-learn"])
print("  ✓ Dependencies installed", flush=True)

# ── Step 2 – train energy model ──────────────────────────────────────────────

banner("Step 2 — Training dummy energy model")
run([PY, "-c", f"""
import pickle, numpy as np
from sklearn.linear_model import LinearRegression
X = np.random.rand(500, 5) * [100, 85, 10, 1800, 6]
y = 0.3*X[:,0] + 0.1*X[:,1] + 0.05*X[:,2] - 0.001*X[:,3] + 0.8*X[:,4]
m = LinearRegression().fit(X, y)
with open(r"{ROOT}/scheduler/energy_model.pkl", "wb") as f:
    import pickle; pickle.dump(m, f)
print("  \\u2713 energy_model.pkl trained and saved", flush=True)
"""])

# ── Step 3 – patch config.yaml ────────────────────────────────────────────────

banner("Step 3 — Patching config.yaml for local simulation")
cfg_path = os.path.join(ROOT, "scheduler", "config.yaml")
cfg_bak  = cfg_path + ".bak"
shutil.copy(cfg_path, cfg_bak)

run([PY, "-c", f"""
import yaml
with open(r"{cfg_path}") as f:
    cfg = yaml.safe_load(f)
cfg["prometheus"]["url"] = "http://localhost:{PROMETHEUS_PORT}"
for node in cfg["nodes"]:
    node["url"] = "http://localhost:{INFERENCE_PORT}/infer"
with open(r"{cfg_path}", "w") as f:
    yaml.dump(cfg, f)
print("  \\u2713 config.yaml patched", flush=True)
"""])

# ── Steps 4-6 – start services ────────────────────────────────────────────────

banner("Step 4 — Starting mock Prometheus")
p_prom = popen([PY, os.path.join(ROOT, "sim", "mock_prometheus.py")])
wait_for_port(PROMETHEUS_PORT, label="mock-prometheus")
print(f"  ✓ Mock Prometheus up on :{PROMETHEUS_PORT}", flush=True)

banner("Step 5 — Starting mock Inference node")
p_infer = popen([PY, os.path.join(ROOT, "sim", "mock_inference.py")],
                env={**os.environ, "PORT": str(INFERENCE_PORT), "NODE_NAME": "pi-sim"})
wait_for_port(INFERENCE_PORT, label="mock-inference")
print(f"  ✓ Mock Inference up on :{INFERENCE_PORT}", flush=True)

banner("Step 6 — Starting Scheduler")
sched_dir = os.path.join(ROOT, "scheduler")
p_sched = popen(
    [PY, "-m", "uvicorn", "main:app",
     "--host", "0.0.0.0", "--port", str(SCHEDULER_PORT)],
    cwd=sched_dir,
    env={**os.environ, "PYTHONPATH": sched_dir}
)
if not wait_for_port(SCHEDULER_PORT, timeout=20, label="scheduler"):
    print("\n  ✗ Scheduler failed to start. Output:\n")
    print(p_sched.stdout.read().decode(errors="replace"))
    for p in [p_sched, p_infer, p_prom]:
        try: p.terminate()
        except: pass
    shutil.copy(cfg_bak, cfg_path)
    sys.exit(1)

print(f"  ✓ Scheduler up on :{SCHEDULER_PORT}", flush=True)
print(f"  ✓ API docs: http://localhost:{SCHEDULER_PORT}/docs", flush=True)

# ── Step 7 – fire requests ────────────────────────────────────────────────────

banner(f"Step 7 — Firing {N_REQUESTS} inference requests")
MODELS   = ["mobilenet_v3", "distilbert"]
results  = []

for i in range(N_REQUESTS):
    model = MODELS[i % 2]
    try:
        res, ms = send_request(model, i)
        m = res["metrics"]
        row = {
            "request":  i + 1,
            "model":    model,
            "node":     res.get("node", "?"),
            "E_hat":    round(m["E_hat"], 3),
            "L_hat":    round(m["L_hat"], 1),
            "T":        round(m["T"], 1),
            "rtt_ms":   ms,
            "ok":       True,
        }
        results.append(row)
        print(f"  [{i+1:03d}] ✓  node={row['node']:6s}  "
              f"Ê={row['E_hat']:.2f}J  L̂={row['L_hat']:.0f}ms  "
              f"T={row['T']:.1f}°C  ({ms:.0f}ms rtt)", flush=True)
    except Exception as e:
        results.append({"request": i+1, "model": model, "ok": False, "error": str(e)})
        print(f"  [{i+1:03d}] ✗  {e}", flush=True)

# ── Step 8 – summary + CSV export ────────────────────────────────────────────

banner("Step 8 — Results Summary")
ok = [r for r in results if r.get("ok")]

if ok:
    nodes_used = sorted(set(r["node"] for r in ok))
    avg_E      = round(sum(r["E_hat"] for r in ok) / len(ok), 3)
    avg_L      = round(sum(r["L_hat"] for r in ok) / len(ok), 1)
    avg_T      = round(sum(r["T"]     for r in ok) / len(ok), 1)
    avg_rtt    = round(sum(r["rtt_ms"] for r in ok) / len(ok), 1)
    sla_viol   = sum(1 for r in ok if r["L_hat"] > 250)

    print(f"  Requests sent      : {len(results)}")
    print(f"  Successful         : {len(ok)}")
    print(f"  SLA violations     : {sla_viol}  (L̂ > 250ms)")
    print(f"  Nodes selected     : {', '.join(nodes_used)}")
    print(f"  Avg Ê (energy)     : {avg_E} J")
    print(f"  Avg L̂ (latency)   : {avg_L} ms")
    print(f"  Avg temperature    : {avg_T} °C")
    print(f"  Avg round-trip     : {avg_rtt} ms")

    # CSV export
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(RESULTS_DIR, f"run_{ts}.csv")
    fields   = ["request", "model", "node", "E_hat", "L_hat", "T", "rtt_ms", "ok"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    print(f"\n  ✓ Results saved → results/run_{ts}.csv")
else:
    print("  No successful requests — check logs above.")

# ── Cleanup ───────────────────────────────────────────────────────────────────

banner("Shutting down")
for proc, name in [(p_sched, "scheduler"), (p_infer, "inference"), (p_prom, "prometheus")]:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill()
    print(f"  ✓ {name} stopped", flush=True)

shutil.copy(cfg_bak, cfg_path)
os.remove(cfg_bak)
print("  ✓ config.yaml restored", flush=True)
print("\n  Simulation complete.\n", flush=True)
