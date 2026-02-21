# Architecture

## Components
- k3s Kubernetes cluster
- Scheduler gateway (FastAPI)
- Inference nodes (ONNX runtime)
- Prometheus metrics
- Grafana dashboards

## Flow
1. Client sends inference request to scheduler
2. Scheduler queries Prometheus for node metrics
3. Scheduler selects node based on scoring
4. Request forwarded to selected inference node
5. Node returns response and exports Prometheus metrics
