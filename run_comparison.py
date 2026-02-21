#!/usr/bin/env python3
"""
Multi-policy benchmark for the Energy-Aware Edge Scheduler.

Runs 4 scheduling weight configurations back-to-back, 50 requests each,
and prints a side-by-side comparison table + saves results/comparison.csv.

Run from the repo root:
    python3 run_comparison.py
    python3 run_comparison.py --requests 100
"""

import subprocess, sys, os, time, json, urllib.request, shutil, csv, argparse
from datetime import datetime

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--requests", type=int, default=50,
                    help="Requests per policy (default: 50)")
args = parser.parse_args()
N = args.requests

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
PY   = os.path.join(VENV, "bin", "python3")
PIP  = os.path.join(VENV, "bin", "pip")

SCHEDULER_PORT  = 8000
INFERENCE_PORT  = 8080
PROMETHEUS_PORT = 9090

RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── 4 policies to benchmark ───────────────────────────────────────────────────
POLICIES = {
    "energy":     {"wE": 0.7,  "wL": 0.2,  "wT": 0.1},
    "latency":    {"wE": 0.2,  "wL": 0.7,  "wT": 0.1},
    "temp_aware": {"wE": 0.3,  "wL": 0.3,  "wT": 0.4},
    "balanced":   {"wE": 0.33, "wL": 0.34, "wT": 0.33},
}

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
    print(f"  [!] {label} on :{port} not ready after {timeout}s", flush=True)
    return False

def send_request(model):
    import uuid
    task = {"task_id": str(uuid.uuid4()), "model": model, "payload": {}}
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

def start_scheduler(cfg_path, sched_dir):
    p = popen(
        [PY, "-m", "uvicorn", "main:app",
         "--host", "0.0.0.0", "--port", str(SCHEDULER_PORT)],
        cwd=sched_dir,
        env={**os.environ, "PYTHONPATH": sched_dir}
    )
    if not wait_for_port(SCHEDULER_PORT, timeout=20, label="scheduler"):
        print(p.stdout.read().decode(errors="replace"))
        return None
    return p

def stop_scheduler(p):
    p.terminate()
    try: p.wait(timeout=5)
    except Exception: p.kill()

# ── Setup: venv, model, config ────────────────────────────────────────────────

banner("Setup — Python environment")
if not os.path.exists(PY):
    run([sys.executable, "-m", "venv", VENV])
run([PIP, "install", "-q",
     "fastapi", "uvicorn[standard]", "requests",
     "pyyaml", "pydantic", "numpy", "scikit-learn"])
print("  ✓ Dependencies ready", flush=True)

banner("Setup — Training energy model")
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

cfg_path  = os.path.join(ROOT, "scheduler", "config.yaml")
cfg_bak   = cfg_path + ".bak"
sched_dir = os.path.join(ROOT, "scheduler")
shutil.copy(cfg_path, cfg_bak)

# Base patch: point to local mock servers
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

# ── Start persistent services (prometheus + inference) ────────────────────────

banner("Starting shared services")
p_prom = popen([PY, os.path.join(ROOT, "sim", "mock_prometheus.py")])
wait_for_port(PROMETHEUS_PORT, label="mock-prometheus")
print(f"  ✓ Mock Prometheus on :{PROMETHEUS_PORT}", flush=True)

p_infer = popen([PY, os.path.join(ROOT, "sim", "mock_inference.py")],
                env={**os.environ, "PORT": str(INFERENCE_PORT)})
wait_for_port(INFERENCE_PORT, label="mock-inference")
print(f"  ✓ Mock Inference on :{INFERENCE_PORT}", flush=True)

# ── Run each policy ───────────────────────────────────────────────────────────

MODELS    = ["mobilenet_v3", "distilbert"]
all_rows  = []
summary   = {}

for policy_name, weights in POLICIES.items():
    banner(f"Policy: {policy_name}  "
           f"(wE={weights['wE']}, wL={weights['wL']}, wT={weights['wT']})")

    # Patch weights into config
    run([PY, "-c", f"""
import yaml
with open(r"{cfg_path}") as f:
    cfg = yaml.safe_load(f)
cfg["scheduler"]["weights"] = {{"wE": {weights["wE"]}, "wL": {weights["wL"]}, "wT": {weights["wT"]}}}
with open(r"{cfg_path}", "w") as f:
    yaml.dump(cfg, f)
"""])

    p_sched = start_scheduler(cfg_path, sched_dir)
    if p_sched is None:
        print(f"  ✗ Scheduler failed for policy={policy_name}, skipping", flush=True)
        continue

    print(f"  ✓ Scheduler up — firing {N} requests ...", flush=True)
    rows, errors = [], 0

    for i in range(N):
        model = MODELS[i % 2]
        try:
            res, ms = send_request(model)
            m = res["metrics"]
            row = {
                "policy":  policy_name,
                "request": i + 1,
                "model":   model,
                "node":    res.get("node", "?"),
                "E_hat":   round(m["E_hat"], 3),
                "L_hat":   round(m["L_hat"], 1),
                "T":       round(m["T"], 1),
                "rtt_ms":  ms,
                "sla_ok":  m["L_hat"] <= 250,
            }
            rows.append(row)
            print(f"    [{i+1:03d}] node={row['node']:6s}  "
                  f"Ê={row['E_hat']:.2f}J  L̂={row['L_hat']:.0f}ms  "
                  f"T={row['T']:.1f}°C", flush=True)
        except Exception as e:
            errors += 1
            print(f"    [{i+1:03d}] ✗ {e}", flush=True)

    stop_scheduler(p_sched)
    # Brief pause so port is free for next run
    time.sleep(2)

    all_rows.extend(rows)

    if rows:
        summary[policy_name] = {
            "success":   len(rows),
            "errors":    errors,
            "avg_E":     round(sum(r["E_hat"]  for r in rows) / len(rows), 3),
            "avg_L":     round(sum(r["L_hat"]  for r in rows) / len(rows), 1),
            "avg_T":     round(sum(r["T"]      for r in rows) / len(rows), 1),
            "avg_rtt":   round(sum(r["rtt_ms"] for r in rows) / len(rows), 1),
            "sla_viol":  sum(1 for r in rows if not r["sla_ok"]),
        }

# ── Stop shared services ──────────────────────────────────────────────────────

for p, name in [(p_infer, "inference"), (p_prom, "prometheus")]:
    p.terminate()
    try: p.wait(timeout=5)
    except: p.kill()

shutil.copy(cfg_bak, cfg_path)
os.remove(cfg_bak)

# ── Comparison table ──────────────────────────────────────────────────────────

banner("Comparison Table")

col = 12
print(f"  {'Policy':<12} {'Avg Ê (J)':>9} {'Avg L̂ (ms)':>11} "
      f"{'Avg T (°C)':>10} {'SLA Viol':>9} {'Errors':>7}")
print(f"  {'-'*12} {'-'*9} {'-'*11} {'-'*10} {'-'*9} {'-'*7}")

for policy, s in summary.items():
    print(f"  {policy:<12} {s['avg_E']:>9.3f} {s['avg_L']:>11.1f} "
          f"{s['avg_T']:>10.1f} {s['sla_viol']:>9} {s['errors']:>7}")

# Best policy per metric
if summary:
    best_E = min(summary, key=lambda p: summary[p]["avg_E"])
    best_L = min(summary, key=lambda p: summary[p]["avg_L"])
    best_T = min(summary, key=lambda p: summary[p]["avg_T"])
    print(f"\n  Best energy    → {best_E}  ({summary[best_E]['avg_E']} J)")
    print(f"  Best latency   → {best_L}  ({summary[best_L]['avg_L']} ms)")
    print(f"  Best temp      → {best_T}  ({summary[best_T]['avg_T']} °C)")

# ── CSV export ────────────────────────────────────────────────────────────────

ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_out = os.path.join(RESULTS_DIR, f"comparison_{ts}.csv")
fields  = ["policy","request","model","node","E_hat","L_hat","T","rtt_ms","sla_ok"]

with open(csv_out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(all_rows)

print(f"\n  ✓ Full results saved → results/comparison_{ts}.csv")
print("\n  Comparison complete.\n", flush=True)
