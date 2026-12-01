#!/usr/bin/env bash
set -euo pipefail
export P112_RUNTIME="$PWD/src/runtime.sh"
source "$P112_RUNTIME"
for f in manifests/B2_CPU_gate.json manifests/reva_lock.json data/history/D4_paired_effects.csv; do
  for ((i=0; i<180; i++)); do
    if [[ -s "$f" ]]; then break; fi
    sleep 4
  done
  test -s "$f"
done
sha256sum -c manifests/prereg.sha256
"$PY112" -B -u src/with_lease.py combination_pilot 240 src/comb112.py pilot
rem=$("$PY112" -c 'import json; print(3600-json.load(open("manifests/combination_pilot_lease.json"))["seconds"])')
"$PY112" -B -u src/with_lease.py combination_test "$rem" src/comb112.py test
"$PY112" -B -u src/evaluate112.py p96 test >logs/h2_p96.log 2>&1
"$PY112" -B -u src/evaluate112.py p0 test >logs/h2_p0.log 2>&1 &
a=$!
"$ALIGNN_PY" -B -u src/evaluate112.py alignn test >logs/h2_alignn.log 2>&1 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
[[ "$status" == 0 ]]
"$PY112" -B -u src/evaluate112.py metrics test >logs/h2_metrics.log 2>&1
"$PY112" -B -u src/analysis112.py test >logs/h2_analysis.log 2>&1
