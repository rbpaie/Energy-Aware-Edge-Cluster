#!/bin/bash
set -e

NAMESPACE=edge-ai
NODES=("inference-pi-1" "inference-pi-2" "inference-pi-3" "inference-pi-4" "inference-pi-5" "inference-pi-6" "inference-pi-7" "inference-pi-8")

sleep 60

RANDOM_NODE=${NODES[$RANDOM % ${#NODES[@]}]}
echo "Simulating failure: deleting pod $RANDOM_NODE"

kubectl -n $NAMESPACE delete pod -l app=$RANDOM_NODE --wait=false
