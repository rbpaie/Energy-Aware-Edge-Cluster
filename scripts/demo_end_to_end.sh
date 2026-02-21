#!/bin/bash
set -e

NAMESPACE=edge-ai

echo "=== Step 0: Install k3s (if needed) ==="
if ! command -v k3s >/dev/null 2>&1; then
  bash infra/k3s/install.sh
fi

echo "=== Step 1: Deploy Prometheus + Grafana ==="
helm upgrade --install edge-prometheus infra/helm/prometheus
helm upgrade --install edge-grafana infra/helm/grafana

echo "=== Step 2: Deploy Scheduler ==="
kubectl apply -f infra/k3s/deploy.yaml

echo "=== Step 3: Deploy Inference Nodes ==="
python infra/k3s/gen_inference_yaml.py
kubectl apply -f infra/k3s/inference-pi-*.yaml

echo "=== Step 4: Wait for pods ==="
kubectl -n $NAMESPACE wait --for=condition=ready pod -l app=scheduler --timeout=120s
kubectl -n $NAMESPACE wait --for=condition=ready pod -l app=inference-pi-1 --timeout=120s

echo "=== Step 5: Run experiments ==="
bash experiments/run_all.sh

echo "=== Step 6: Collect metrics + plot ==="
bash experiments/report.sh

echo "=== Step 7: Generate LaTeX figures ==="
python experiments/latex_figures.py

echo "=== Step 8: Compile LaTeX paper ==="
pdflatex -output-directory paper paper/main.tex

echo "=== DONE ==="
echo "Paper PDF: paper/main.pdf"
echo "Figures PDF: experiments/figures.pdf"
