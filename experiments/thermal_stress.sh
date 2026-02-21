#!/bin/bash
set -e

for node in pi-1 pi-2 pi-3 pi-4; do
  ssh $node "sudo apt-get update && sudo apt-get install -y stress-ng"
  ssh $node "stress-ng --cpu 4 --timeout 300s" &
done

wait
echo "Thermal stress completed."
