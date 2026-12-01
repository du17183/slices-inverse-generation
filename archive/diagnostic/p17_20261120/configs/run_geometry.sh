#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
for ((i=0; i<2000; i++)); do
  test ! -f logs/A_cpu_exit.txt || break
  sleep 3
done
test "$(cat logs/A_cpu_exit.txt)" = 0
sha256sum -c --quiet configs/{B_input,geometry_source}.sha256
sha256sum -c --quiet configs/pilot_rules.sha256
stage=A
trap 'rc=$?; printf "%s %s\n" "$stage" "$rc"; echo "$rc" > "logs/${stage}_geometry_exit.txt"' EXIT
"$PY" -Bu src/report_results.py A
stage=B
"$PY" -Bu src/audit_geometry.py > logs/B_audit.log 2>&1
"$PY" -Bu src/physical_diagnostics.py > logs/B_cpu_singlepoints.log 2>&1
"$PY" -Bu src/report_results.py B
echo 0 > logs/B_geometry_exit.txt
stage=C
"$PY" -Bu src/geometry_fit.py C > logs/C_fit.log 2>&1
"$PY" -Bu src/report_results.py C
echo 0 > logs/C_geometry_exit.txt
stage=D
"$PY" -Bu src/adjacency.py > logs/D_adjacency.log 2>&1
"$PY" -Bu src/report_results.py D
echo 0 > logs/D_geometry_exit.txt
stage=E
"$PY" -Bu src/geometry_fit.py E > logs/E_fit.log 2>&1
"$PY" -Bu src/report_results.py E
