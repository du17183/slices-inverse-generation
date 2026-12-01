#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
for ((i=0;i<800;i++)); do
  test ! -f logs/D_exit.txt || break
  sleep 3
done
test "$(cat logs/D_exit.txt)" = 0
sha256sum -c --quiet configs/{protocol,edge_rule_inputs,orbit_coverage_screen}.sha256
trap 'rc=$?; echo "$rc" > logs/analysis_exit.txt' EXIT
"$PY" -Bu src/test_mechanisms.py > logs/mechanism_tests.log 2>&1
"$PY" -Bu src/summarize_p18.py admission
if "$PY" -B -c 'import json,sys; d=json.load(open("results/p18/independent_admission.json")); sys.exit(0 if d["B2"]["decision"]==d["T2"]["decision"]=="PASS" else 1)'; then
  "$PY" -Bu src/confidence_refinement.py joint > logs/D_joint_cpu.log 2>&1
fi
"$PY" -Bu src/summarize_p18.py final
"$PY" -Bu src/orbit_coverage_screen.py > logs/orbit_coverage_screen.log 2>&1
