#!/bin/bash
set -e

function run_scenario {
  POLICY=$1
  RATE=$2
  DURATION=$3
  echo "Running scenario: $POLICY, rate=$RATE, duration=$DURATION"
  kubectl -n edge-ai set env deployment/scheduler POLICY=$POLICY

  kubectl -n edge-ai run workload-gen --image=yourrepo/workload:latest --restart=Never \
    -- /bin/sh -c "python generator.py --rate $RATE --duration $DURATION"

  sleep $((DURATION + 10))
  kubectl -n edge-ai delete pod workload-gen || true
}

run_scenario "round_robin" 0.5 300
run_scenario "energy" 0.5 300
run_scenario "adaptive" 0.5 300
run_scenario "energy" 0.8 300
run_scenario "adaptive" 2.0 300
