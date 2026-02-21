from fastapi import FastAPI, HTTPException
import requests, yaml, time, math, os
from pydantic import BaseModel
import numpy as np
from adaptive_policy import AdaptivePolicy
from energy_model import EnergyModel

app = FastAPI()
CONFIG = yaml.safe_load(open("config.yaml"))
PROM_URL = CONFIG["prometheus"]["url"]

policy_engine = AdaptivePolicy()
energy_model = EnergyModel()
energy_model.load()

class Task(BaseModel):
    task_id: str
    model: str
    payload: dict

def query_prometheus(query: str):
    res = requests.get(f"{PROM_URL}/api/v1/query", params={"query": query})
    data = res.json()
    if data["status"] != "success":
        raise HTTPException(status_code=500, detail="Prometheus query failed")
    return data["data"]["result"]

def get_latest_value(metric: str, node: str):
    q = f'{metric}{{node="{node}"}}'
    r = query_prometheus(q)
    if len(r) == 0:
        return None
    return float(r[0]["value"][1])

def get_node_type(node_name):
    for n in CONFIG["nodes"]:
        if n["name"] == node_name:
            return n["type"]
    return "pi"

DEVICE_PRIORITIES = {"pi": 1.0, "jetson": 0.8, "nuc": 0.6}

def get_global_metrics():
    avg_temp = float(query_prometheus('avg(node_temperature_celsius)')[0]["value"][1])
    p95_latency = float(query_prometheus('histogram_quantile(0.95, sum(rate(ai_task_latency_ms_bucket[5m])) by (le))')[0]["value"][1])
    return avg_temp, p95_latency

def score_node(node_name: str, task: Task, policy: str):
    u = get_latest_value("node_cpu_utilization", node_name) or 0.0
    T = get_latest_value("node_temperature_celsius", node_name) or 0.0
    f = get_latest_value("node_cpu_freq_mhz", node_name) or 1000.0
    q = get_latest_value("node_queue_length", node_name) or 0.0
    n = get_latest_value("node_network_rtt_ms", node_name) or 1.0
    P = get_latest_value("node_power_watts", node_name) or 2.0

    r_t = 80.0 if task.model == "mobilenet_v3" else 120.0

    if policy == "latency":
        wE, wL, wT = 0.2, 0.7, 0.1
    elif policy == "temp_aware":
        wE, wL, wT = 0.3, 0.3, 0.4
    else:
        wE, wL, wT = 0.6, 0.3, 0.1

    X = np.array([[u, T, q, f, P]])
    E_hat = energy_model.predict(X)[0]
    L_hat = n + (r_t / f) * (1 + q)

    Tmax = CONFIG["scheduler"]["Tmax_c"]
    device_bias = DEVICE_PRIORITIES.get(get_node_type(node_name), 1.0)

    score = (wE*E_hat + wL*L_hat + wT*(T/Tmax)) * device_bias

    return {
        "score": score,
        "E_hat": E_hat,
        "L_hat": L_hat,
        "T": T,
        "u": u,
        "q": q,
        "n": n,
        "P": P,
        "Lmax": CONFIG["scheduler"]["Lmax_ms"]
    }

@app.post("/infer")
def infer(task: Task):
    avg_temp, p95_latency = get_global_metrics()
    policy = policy_engine.decide(avg_temp, p95_latency)

    candidates = []
    for n in CONFIG["nodes"]:
        sc = score_node(n["name"], task, policy)
        if sc["L_hat"] <= sc["Lmax"] and sc["T"] < CONFIG["scheduler"]["Tmax_c"]:
            candidates.append((n["name"], sc, n["url"]))

    if not candidates:
        raise HTTPException(status_code=503, detail="No available nodes")

    selected = min(candidates, key=lambda x: x[1]["score"])

    res = requests.post(selected[2], json=task.dict(), timeout=10)
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail="Inference node failed")

    return {"node": selected[0], "metrics": selected[1], "result": res.json()}
