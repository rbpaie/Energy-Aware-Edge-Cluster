import requests
import pandas as pd

PROM = "http://prometheus:9090"

def query_range(q, start, end, step="5s"):
    r = requests.get(f"{PROM}/api/v1/query_range", params={
        "query": q,
        "start": start,
        "end": end,
        "step": step
    }).json()
    return r["data"]["result"]

def save_csv(metric, filename, start, end):
    res = query_range(metric, start, end)
    rows = []
    for series in res:
        node = series["metric"].get("node", "unknown")
        for ts, val in series["values"]:
            rows.append({"node": node, "time": float(ts), "value": float(val)})
    pd.DataFrame(rows).to_csv(filename, index=False)

if __name__ == "__main__":
    start = "2026-02-06T00:00:00Z"
    end = "2026-02-06T00:20:00Z"

    save_csv("node_temperature_celsius", "temperature.csv", start, end)
    save_csv("ai_task_latency_ms", "latency.csv", start, end)
