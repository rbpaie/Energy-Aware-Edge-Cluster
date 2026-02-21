#!/bin/bash
# ================================================================
# Run the Energy-Aware Scheduler locally (no Kubernetes needed)
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/scheduler"

echo "=== Step 1: Creating Python virtual environment ==="
python3 -m venv .venv
source .venv/bin/activate

echo "=== Step 2: Installing dependencies ==="
pip install -q -r requirements.txt

echo "=== Step 3: Generating dummy energy model ==="
python3 - <<'EOF'
import pickle
import numpy as np
from sklearn.linear_model import LinearRegression

# Train with synthetic data: [cpu_util, temp, queue, freq, power] -> energy
X = np.random.rand(200, 5) * [100, 85, 10, 1800, 5]
y = 0.3*X[:,0] + 0.1*X[:,1] + 0.05*X[:,2] - 0.001*X[:,3] + 0.8*X[:,4]

model = LinearRegression()
model.fit(X, y)
with open("energy_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("energy_model.pkl created.")
EOF

echo "=== Step 4: Patching config for local run (no real Prometheus) ==="
python3 - <<'EOF'
import yaml

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["prometheus"]["url"] = "http://localhost:9090"
with open("config.yaml", "w") as f:
    yaml.dump(cfg, f)
print("config.yaml updated.")
EOF

echo "=== Step 5: Starting scheduler on http://localhost:8000 ==="
echo ""
echo "  API docs:  http://localhost:8000/docs"
echo "  Endpoint:  POST http://localhost:8000/infer"
echo ""
echo "  (Prometheus queries will fail without a running Prometheus,"
echo "   but the server itself will start. Press Ctrl+C to stop.)"
echo ""

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
