#!/usr/bin/env bash
set -euo pipefail
export P112_RUNTIME="$PWD/src/runtime.sh"
source "$P112_RUNTIME"
test -s data/test/D4_decision.json
"$PY112" -B -u src/with_lease.py reva_pilot 300 src/reva_train112.py 11200 pilot
test -s manifests/H3_pilot_gate.json
for seed in 11201 11202 11203; do
    rem=$("$PY112" -c 'import json,pathlib; print(12600-sum(json.load(open(p))["seconds"] for p in pathlib.Path("manifests").glob("reva*_lease.json")))')
    "$PY112" -B -u src/with_lease.py "reva_train_$seed" "$rem" src/reva_train112.py "$seed" formal
done
rem=$("$PY112" -c 'import json,pathlib; print(12600-sum(json.load(open(p))["seconds"] for p in pathlib.Path("manifests").glob("reva*_lease.json")))')
"$PY112" -B -u src/with_lease.py reva_generate "$rem" src/reva_generate112.py
"$PY112" -B -u src/evaluate112.py p96 reva >logs/h4_p96.log 2>&1
"$PY112" -B -u src/evaluate112.py p0 reva >logs/h4_p0.log 2>&1 &
a=$!
"$ALIGNN_PY" -B -u src/evaluate112.py alignn reva >logs/h4_alignn.log 2>&1 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
[[ "$status" == 0 ]]
"$PY112" -B -u src/evaluate112.py metrics reva >logs/h4_metrics.log 2>&1
"$PY112" -B -u src/reva_stats112.py >logs/h4_analysis.log 2>&1
