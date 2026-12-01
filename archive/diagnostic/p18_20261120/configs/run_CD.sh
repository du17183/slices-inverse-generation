#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
for ((i=0;i<800;i++)); do
  test ! -f logs/B_exit.txt || break
  sleep 3
done
test "$(cat logs/B_exit.txt)" = 0
sha256sum -c --quiet configs/{protocol,pilot_rounds,confidence_stress}.sha256
stage=C
trap 'rc=$?; echo "$rc" > "logs/${stage}_exit.txt"' EXIT
"$PY" -Bu src/edge_confidence.py > logs/C_cpu.log 2>&1
sha256sum results/p18/{control_calibration,control_edge_persistence}.csv results/p18/confidence_rule_registration.json > configs/edge_rule_inputs.sha256
echo 0 > logs/C_exit.txt
stage=D
"$PY" -Bu src/confidence_refinement.py independent > logs/D_cpu.log 2>&1
