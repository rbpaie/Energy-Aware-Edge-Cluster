from fastapi import FastAPI
from prometheus_client import start_http_server, Histogram, Counter
import time, os, numpy as np
from onnx_infer import ONNXModel

app = FastAPI()

NODE = os.getenv("NODE_NAME", "pi-1")
MODEL = os.getenv("MODEL_NAME", "mobilenet_v3")

LATENCY = Histogram("ai_task_latency_ms", "Inference latency", ["model", "node"])
SUCCESS = Counter("ai_task_success_total", "Successful tasks", ["model", "node"])
FAIL = Counter("ai_task_failure_total", "Failed tasks", ["model", "node"])

model_path = "/models/mobilenet_v3.onnx"
onnx = ONNXModel(model_path)

@app.on_event("startup")
def start_metrics():
    start_http_server(8001)

@app.post("/infer")
def infer(task: dict):
    start = time.time()
    try:
        img = np.random.rand(224, 224, 3).astype(np.float32)
        out = onnx.predict(img)

        latency = (time.time() - start) * 1000
        LATENCY.labels(model=MODEL, node=NODE).observe(latency)
        SUCCESS.labels(model=MODEL, node=NODE).inc()

        return {"task_id": task["task_id"], "latency_ms": latency, "output_shape": out.shape}
    except Exception as e:
        FAIL.labels(model=MODEL, node=NODE).inc()
        return {"error": str(e)}
