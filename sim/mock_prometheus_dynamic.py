"""
Dynamic mock Prometheus — metrics change over time to simulate real cluster behaviour:

  0–60s   : Normal operation, temps 45–60°C
  60–120s : Thermal stress — temps rise to 70–80°C  (triggers temp_aware policy)
  120–180s: Cool-down — temps fall back to 45–55°C
  180s+   : High load — p95 latency spikes > 200ms  (triggers latency policy)

Listens on PORT env var (default 9090).
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json, time, math, random, re, os
from urllib.parse import urlparse, parse_qs

START = time.time()
PORT  = int(os.getenv("PORT", 9090))

def phase():
    t = time.time() - START
    if   t < 60:   return "normal"
    elif t < 120:  return "thermal_stress"
    elif t < 180:  return "cooldown"
    else:          return "high_load"

def get_temp(node_id):
    t   = time.time() - START
    p   = phase()
    base = 45 + node_id * 2          # nodes have slightly different baselines
    if p == "normal":
        return round(base + random.uniform(0, 8), 1)
    elif p == "thermal_stress":
        ramp = min(1.0, (t - 60) / 60)
        return round(base + 20 * ramp + random.uniform(0, 5), 1)
    elif p == "cooldown":
        ramp = 1.0 - min(1.0, (t - 120) / 60)
        return round(base + 20 * ramp + random.uniform(0, 4), 1)
    else:   # high_load
        return round(base + random.uniform(5, 12), 1)

def get_p95_latency():
    p = phase()
    if p == "high_load":
        t    = time.time() - START
        ramp = min(1.0, (t - 180) / 60)
        return round(150 + 100 * ramp + random.uniform(0, 20), 1)
    return round(random.uniform(120, 165), 1)

def get_val(metric, node_id):
    if metric == "node_temperature_celsius":
        return str(get_temp(node_id))
    mapping = {
        "node_cpu_utilization": round(random.uniform(20, 80), 1),
        "node_cpu_freq_mhz":    round(random.uniform(800, 1800), 0),
        "node_queue_length":    round(random.uniform(0, 4), 1),
        "node_network_rtt_ms":  round(random.uniform(1, 15), 1),
        "node_power_watts":     round(random.uniform(2.0, 6.5), 2),
    }
    return str(mapping.get(metric, 1.0))

class DynPrometheus(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/v1/query":
            self.send_response(404); self.end_headers(); return

        query = parse_qs(parsed.query).get("query", [""])[0]
        ts    = time.time()
        p     = phase()

        if query.startswith("avg("):
            avg_t = round(sum(get_temp(i) for i in range(8)) / 8, 1)
            result = [{"metric": {}, "value": [ts, str(avg_t)]}]
        elif "histogram_quantile" in query:
            result = [{"metric": {}, "value": [ts, str(get_p95_latency())]}]
        else:
            metric   = query.split("{")[0]
            node_m   = re.search(r'node="pi-(\d+)"', query)
            node_id  = int(node_m.group(1)) - 1 if node_m else 0
            node_str = f"pi-{node_id+1}"
            result   = [{"metric": {"node": node_str},
                         "value":  [ts, get_val(metric, node_id)]}]

        body = json.dumps({"status": "success",
                           "data":   {"resultType": "vector", "result": result}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *_): pass

if __name__ == "__main__":
    elapsed = lambda: round(time.time() - START, 1)
    print(f"[dynamic-prometheus] Listening on :{PORT}", flush=True)
    print(f"  0–60s   → Normal     (45–60°C)", flush=True)
    print(f"  60–120s → Thermal stress (→ 80°C, triggers temp_aware policy)", flush=True)
    print(f"  120–180s→ Cool-down", flush=True)
    print(f"  180s+   → High load  (p95 latency spikes, triggers latency policy)", flush=True)
    HTTPServer(("0.0.0.0", PORT), DynPrometheus).serve_forever()
