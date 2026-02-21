"""
Mock Prometheus server — returns synthetic node metrics for local simulation.
Listens on port 9090, responds to /api/v1/query in Prometheus format.
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json, time, random, re
from urllib.parse import urlparse, parse_qs

# Per-node state: slightly different values per node so scheduler picks winners
NODE_PROFILES = {
    f"pi-{i}": {
        "cpu":   round(random.uniform(20, 85), 1),
        "temp":  round(random.uniform(42, 72), 1),
        "freq":  round(random.uniform(800, 1800), 0),
        "queue": round(random.uniform(0, 4), 1),
        "rtt":   round(random.uniform(1, 15), 1),
        "power": round(random.uniform(2.0, 6.5), 2),
    }
    for i in range(1, 9)
}

def get_val(metric, node):
    p = NODE_PROFILES.get(node, NODE_PROFILES["pi-1"])
    mapping = {
        "node_cpu_utilization":    p["cpu"],
        "node_temperature_celsius": p["temp"],
        "node_cpu_freq_mhz":       p["freq"],
        "node_queue_length":       p["queue"],
        "node_network_rtt_ms":     p["rtt"],
        "node_power_watts":        p["power"],
    }
    return str(mapping.get(metric, 1.0))

class MockPrometheus(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/v1/query":
            self.send_response(404); self.end_headers(); return

        query = parse_qs(parsed.query).get("query", [""])[0]
        ts = time.time()

        # Global avg temperature
        if query.startswith("avg("):
            avg_t = round(sum(p["temp"] for p in NODE_PROFILES.values()) / 8, 1)
            result = [{"metric": {}, "value": [ts, str(avg_t)]}]

        # p95 latency (histogram_quantile)
        elif "histogram_quantile" in query:
            result = [{"metric": {}, "value": [ts, "168.0"]}]

        # Per-node metric  e.g.  node_cpu_utilization{node="pi-3"}
        else:
            metric = query.split("{")[0]
            node_m = re.search(r'node="([^"]+)"', query)
            node   = node_m.group(1) if node_m else "pi-1"
            result = [{"metric": {"node": node}, "value": [ts, get_val(metric, node)]}]

        body = json.dumps({"status": "success",
                           "data": {"resultType": "vector", "result": result}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *_):
        pass  # silence request logs

if __name__ == "__main__":
    srv = HTTPServer(("0.0.0.0", 9090), MockPrometheus)
    print("[mock-prometheus] Listening on :9090", flush=True)
    srv.serve_forever()
