"""
Mock inference server — mimics all 8 Pi nodes on a single port.
Returns a dummy inference result with a realistic simulated latency.
Listens on PORT env var (default 8080).
"""
import time, random, os
from http.server import HTTPServer, BaseHTTPRequestHandler
import json

NODE = os.getenv("NODE_NAME", "pi-sim")
PORT = int(os.getenv("PORT", 8080))

class MockInference(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body   = json.loads(self.rfile.read(length)) if length else {}

        # Simulate realistic inference latency (80–220 ms)
        latency_ms = random.uniform(80, 220)
        time.sleep(latency_ms / 1000)

        resp = json.dumps({
            "task_id":      body.get("task_id", "unknown"),
            "node":         NODE,
            "latency_ms":   round(latency_ms, 2),
            "output_shape": [1, 1000],
        })
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(resp.encode())

    def log_message(self, *_):
        pass

if __name__ == "__main__":
    srv = HTTPServer(("0.0.0.0", PORT), MockInference)
    print(f"[mock-inference] Node={NODE} Listening on :{PORT}", flush=True)
    srv.serve_forever()
