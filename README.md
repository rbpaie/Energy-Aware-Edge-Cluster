# Edge AI Energy-Aware Scheduler

This repository implements an energy-aware scheduler for edge AI inference on an 8-node Raspberry Pi cluster.

## Features
- Energy-aware scheduling using Prometheus metrics
- Adaptive policy switching based on temperature and latency
- Real hardware evaluation
- Prometheus + Grafana monitoring
- Automated experiment runner
- Heterogeneous device support (Pi + Jetson + NUC)

## Quick Start
Run the full demo:

```bash
bash scripts/demo_end_to_end.sh
```

## Paper
See `paper/main.tex` for the full draft.

## License
MIT
