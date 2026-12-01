#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
for ((i=0; i<1000; i++)); do
  test ! -f logs/E_geometry_exit.txt || break
  sleep 3
done
test "$(cat logs/E_geometry_exit.txt)" = 0
sha256sum -c --quiet configs/{B_input,geometry_source,pilot_rules}.sha256
trap 'rc=$?; echo "$rc" > logs/G3_repair_exit.txt' EXIT
"$PY" -Bu src/geometry_fit.py G3_repair
"$PY" -Bu src/merge_G3_repair.py
"$PY" -Bu src/report_results.py C
