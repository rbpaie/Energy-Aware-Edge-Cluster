#!/usr/bin/env python3
"""
Sustained load test for the Energy-Aware Edge Scheduler.

Runs for a fixed duration with concurrent workers and a ramp-up phase.
Prints live stats every 10s and saves a detailed CSV at the end.

Run from repo root:
    python3 run_load_test.py                        # 2 min, 4 workers
    python3 run_load_test.py --duration 300         # 5 min
    python3 run_load_test.py --duration 120 --workers 8 --ramp 20
"""

import subprocess, sys, os, time, json, urllib.request, shutil
import threading, queue, csv, argparse
from datetime import datetime
from collections import deque

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--duration", type=int,   default=120, help="Test duration in seconds (default: 120)")
parser.add_argument("--workers",  type=int,   default=4,   help="Concurrent request workers (default: 4)")
parser.add_argument("--ramp",     type=int,   default=15,  help="Ramp-up seconds before full load (default: 15)")
parser.add_argument("--rate",     type=float, default=0.0, help="Max requests/sec per worker, 0=unlimited (default: 0)")
args = parser.parse_args()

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
    print(f"  [!] {label} on :{port} not ready", flush=True)
    return False

# ── Setup ─────────────────────────────────────────────────────────────────────

banner("Setup — Python environment")
if not os.path.exists(PY):
    run([sys.executable, "-m", "venv", VENV])
run([PIP, "install", "-q",
     "fastapi", "uvicorn[standard]", "requests",
     "pyyaml", "pydantic", "numpy", "scikit-learn"])
print("  ✓ Dependencies ready", flush=True)

run([PY, "-c", f"""
import pickle, numpy as np
from sklearn.linear_model import LinearRegression
X = np.random.rand(500, 5) * [100, 85, 10, 1800, 6]
y = 0.3*X[:,0] + 0.1*X[:,1] + 0.05*X[:,2] - 0.001*X[:,3] + 0.8*X[:,4]
m = LinearRegression().fit(X, y)
with open(r"{ROOT}/scheduler/energy_model.pkl", "wb") as f:
    pickle.dump(m, f)
print("  \\u2713 energy_model.pkl ready", flush=True)
"""])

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

# ── Start services ────────────────────────────────────────────────────────────

banner("Starting services")
p_prom = popen([PY, os.path.join(ROOT, "sim", "mock_prometheus.py")])
wait_for_port(PROMETHEUS_PORT, label="prometheus"); print(f"  ✓ Prometheus :{PROMETHEUS_PORT}", flush=True)

p_infer = popen([PY, os.path.join(ROOT, "sim", "mock_inference.py")],
                env={**os.environ, "PORT": str(INFERENCE_PORT)})
wait_for_port(INFERENCE_PORT, label="inference"); print(f"  ✓ Inference  :{INFERENCE_PORT}", flush=True)

sched_dir = os.path.join(ROOT, "scheduler")
p_sched = popen(
    [PY, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", str(SCHEDULER_PORT)],
    cwd=sched_dir, env={**os.environ, "PYTHONPATH": sched_dir}
)
if not wait_for_port(SCHEDULER_PORT, timeout=20, label="scheduler"):
    print(p_sched.stdout.read().decode(errors="replace"))
    for p in [p_sched, p_infer, p_prom]:
        try: p.terminate()
        except: pass
    shutil.copy(cfg_bak, cfg_path); sys.exit(1)
print(f"  ✓ Scheduler  :{SCHEDULER_PORT}", flush=True)

# ── Load test ─────────────────────────────────────────────────────────────────

banner(f"Load Test  |  duration={args.duration}s  workers={args.workers}  ramp={args.ramp}s")
print(f"  Firing requests until t={args.duration}s ...\n", flush=True)

results_q  = queue.Queue()
MODELS     = ["mobilenet_v3", "distilbert"]
stop_event = threading.Event()
test_start = time.time()

def worker(worker_id):
    import uuid, random
    req_num = 0
    while not stop_event.is_set():
        # Ramp-up: stagger workers so they start gradually
        elapsed = time.time() - test_start
        if elapsed < args.ramp:
            ramp_fraction = elapsed / args.ramp
            active_workers = max(1, int(ramp_fraction * args.workers))
            if worker_id >= active_workers:
                time.sleep(0.1)
                continue

        model = MODELS[req_num % 2]
        task  = {"task_id": str(uuid.uuid4()), "model": model, "payload": {}}
        req   = urllib.request.Request(
            f"http://localhost:{SCHEDULER_PORT}/infer",
            data=json.dumps(task).encode(),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        t0 = time.time()
        try:
            res = json.loads(urllib.request.urlopen(req, timeout=10).read())
            ms  = round((time.time() - t0) * 1000, 1)
            m   = res["metrics"]
            results_q.put({
                "t":        round(time.time() - test_start, 2),
                "worker":   worker_id,
                "model":    model,
                "node":     res.get("node", "?"),
                "E_hat":    round(m["E_hat"], 3),
                "L_hat":    round(m["L_hat"], 1),
                "T":        round(m["T"], 1),
                "rtt_ms":   ms,
                "ok":       True,
            })
        except Exception as e:
            results_q.put({"t": round(time.time()-test_start,2),
                           "worker": worker_id, "ok": False, "error": str(e)})

        if args.rate > 0:
            time.sleep(1.0 / args.rate)
        req_num += 1

# Start workers
threads = [threading.Thread(target=worker, args=(i,), daemon=True)
           for i in range(args.workers)]
for t in threads: t.start()

# Live stats loop
all_results   = []
window        = deque(maxlen=50)   # sliding window for live throughput
last_print    = test_start
PRINT_EVERY   = 10  # seconds

try:
    while time.time() - test_start < args.duration:
        # Drain queue
        while True:
            try:
                r = results_q.get_nowait()
                all_results.append(r)
                if r.get("ok"):
                    window.append(r)
            except queue.Empty:
                break

        now = time.time()
        if now - last_print >= PRINT_EVERY:
            elapsed  = round(now - test_start)
            total    = len(all_results)
            ok_all   = [r for r in all_results if r.get("ok")]
            errors   = total - len(ok_all)
            tput     = round(len(ok_all) / max(elapsed, 1), 2)
            win_ok   = [r for r in window if r.get("ok")]
            avg_E    = round(sum(r["E_hat"]  for r in win_ok) / len(win_ok), 3) if win_ok else 0
            avg_L    = round(sum(r["L_hat"]  for r in win_ok) / len(win_ok), 1) if win_ok else 0
            avg_T    = round(sum(r["T"]      for r in win_ok) / len(win_ok), 1) if win_ok else 0
            avg_rtt  = round(sum(r["rtt_ms"] for r in win_ok) / len(win_ok), 1) if win_ok else 0
            print(f"  t={elapsed:>4}s | reqs={total:>5} | ok={len(ok_all):>5} | "
                  f"err={errors:>3} | tput={tput:.2f}/s | "
                  f"Ê={avg_E:.2f}J | L̂={avg_L:.0f}ms | T={avg_T:.1f}°C | rtt={avg_rtt:.0f}ms",
                  flush=True)
            last_print = now

        time.sleep(0.5)

finally:
    stop_event.set()
    for t in threads: t.join(timeout=3)

# Final drain
while True:
    try:
        all_results.append(results_q.get_nowait())
    except queue.Empty:
        break

# ── Final summary ─────────────────────────────────────────────────────────────

banner("Final Summary")
ok     = [r for r in all_results if r.get("ok")]
errors = len(all_results) - len(ok)

if ok:
    duration_actual = max(r["t"] for r in ok)
    tput     = round(len(ok) / duration_actual, 2)
    avg_E    = round(sum(r["E_hat"]  for r in ok) / len(ok), 3)
    avg_L    = round(sum(r["L_hat"]  for r in ok) / len(ok), 1)
    p95_L    = sorted(r["L_hat"] for r in ok)[int(len(ok)*0.95)]
    avg_T    = round(sum(r["T"]      for r in ok) / len(ok), 1)
    avg_rtt  = round(sum(r["rtt_ms"] for r in ok) / len(ok), 1)
    sla_viol = sum(1 for r in ok if r["L_hat"] > 250)
    nodes    = sorted(set(r["node"] for r in ok))

    print(f"  Duration          : {args.duration}s")
    print(f"  Total requests    : {len(all_results)}")
    print(f"  Successful        : {len(ok)}")
    print(f"  Errors            : {errors}")
    print(f"  Throughput        : {tput} req/s")
    print(f"  SLA violations    : {sla_viol}  (L̂ > 250ms)")
    print(f"  Nodes used        : {', '.join(nodes)}")
    print(f"  Avg Ê (energy)    : {avg_E} J")
    print(f"  Avg L̂ (latency)  : {avg_L} ms")
    print(f"  p95 L̂ (latency)  : {p95_L} ms")
    print(f"  Avg temperature   : {avg_T} °C")
    print(f"  Avg round-trip    : {avg_rtt} ms")

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(RESULTS_DIR, f"loadtest_{ts}.csv")
    fields   = ["t","worker","model","node","E_hat","L_hat","T","rtt_ms","ok","error"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_results)
    print(f"\n  ✓ Results saved → results/loadtest_{ts}.csv")
else:
    print("  No successful requests.")

# ── Cleanup ───────────────────────────────────────────────────────────────────

banner("Shutting down")
for proc, name in [(p_sched,"scheduler"),(p_infer,"inference"),(p_prom,"prometheus")]:
    proc.terminate()
    try: proc.wait(timeout=5)
    except: proc.kill()
    print(f"  ✓ {name} stopped", flush=True)

shutil.copy(cfg_bak, cfg_path)
os.remove(cfg_bak)
print("  ✓ config.yaml restored\n  Load test complete.\n", flush=True)
