#!/usr/bin/env bash
set -euo pipefail
export P111_RUNTIME="$PWD/src/runtime.sh"
source "$P111_RUNTIME"
phase="$1"
if [[ "$phase" == pilot ]]; then
  for ((i=0; i<120; i++)); do
    test -s manifests/pilot_lease.json && break
    sleep 4
  done
fi
"$PY111" -c "import json; assert json.load(open('manifests/${phase}_lease.json'))['status']=='PASS'"
"$PY111" -u src/reconstruct111.py "$phase" >"logs/${phase}_p96.log" 2>&1
"$PY111" -u src/property111.py "$phase" p0 >"logs/${phase}_p0.log" 2>&1 &
a=$!
"$ALIGNN_PY" -u src/property111.py "$phase" alignn >"logs/${phase}_alignn.log" 2>&1 &
b=$!
flag=0
wait "$a" || flag=1
wait "$b" || flag=1
exit "$flag"
