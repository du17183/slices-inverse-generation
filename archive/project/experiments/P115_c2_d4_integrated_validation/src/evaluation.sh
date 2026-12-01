#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime.sh
stage="$1"
test "$(hostname -s)" = compute-2
sha256sum -c manifests/{prereg,cpu_backend_addendum,cpu_parallelism_addendum}.sha256
"$PY115" -B -c 'import json,sys; x=json.load(open(f"manifests/{sys.argv[1]}_lease.json")); assert x["status"]=="PASS" and x["device_released"]' "$stage"
"$PY115" -B -u src/eval115.py p96 "$stage" > "logs/${stage}_p96.log" 2>&1
"$PY115" -B -u src/eval115.py p0 "$stage" > "logs/${stage}_p0.log" 2>&1 &
a=$!
"$ALIGNN_PY" -B -u src/eval115.py alignn "$stage" > "logs/${stage}_alignn.log" 2>&1 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
[[ "$status" == 0 ]]
"$PY115" -B -u src/eval115.py metrics "$stage" > "logs/${stage}_metrics.log" 2>&1
touch "logs/${stage}_raw_complete"
