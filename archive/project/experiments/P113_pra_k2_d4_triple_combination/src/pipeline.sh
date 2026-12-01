#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime.sh
sha256sum -c manifests/prereg.sha256
cpu_eval() {
  local stage="$1" a b status=0
  "$PY113" -B -u src/evaluate113.py p96 "$stage" > "logs/${stage}_p96.log" 2>&1
  "$PY113" -B -u src/evaluate113.py p0 "$stage" > "logs/${stage}_p0.log" 2>&1 &
  a=$!
  "$ALIGNN_PY" -B -u src/evaluate113.py alignn "$stage" > "logs/${stage}_alignn.log" 2>&1 &
  b=$!
  wait "$a" || status=1
  wait "$b" || status=1
  [[ "$status" == 0 ]]
  "$PY113" -B -u src/evaluate113.py metrics "$stage" > "logs/${stage}_metrics.log" 2>&1
  "$PY113" -B -u src/select113.py "$stage"
}
"$PY113" -B -u src/with_lease.py pilot 600 src/generate113.py pilot
cpu_eval pilot
"$PY113" -B -u src/pilot113.py
left=$("$PY113" -c 'import json; print(3600-json.load(open("manifests/pilot_lease.json"))["seconds"])')
"$PY113" -B -u src/with_lease.py test "$left" src/generate113.py test
cpu_eval test
touch logs/raw_pipeline_complete
