#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
test -s manifests/smoke_acceptance.json
sha256sum src/{common101.py,generate101.py,launch101.py,eval*py,env.sh,run_formal.sh} manifests/smoke_acceptance.json > manifests/runtime_formal.sha256
"$PY101" -u src/launch101.py formal > logs/formal_controller.log 2>&1 &
generation=$!
"$PY101" -u src/evaluate101.py p96 24 > logs/p96_reconstruction.log 2>&1 &
reconstruct=$!
"$ALIGNN_PY" -u src/evaluate101.py ALIGNN 6 > logs/ALIGNN.log 2>&1 &
alignn=$!
"$PY101" -u src/evaluate101.py P0 6 > logs/P0.log 2>&1 &
p0=$!
"$PY101" -u src/evaluate101.py match 6 > logs/matching.log 2>&1 &
match=$!
result=0
for pid in "$generation" "$reconstruct" "$alignn" "$p0" "$match"; do
    set +e
    wait "$pid"
    code=$?
    set -e
    printf '%s %s\n' "$pid" "$code"
    if [[ "$code" != 0 ]]; then result=1; fi
done
exit "$result"
