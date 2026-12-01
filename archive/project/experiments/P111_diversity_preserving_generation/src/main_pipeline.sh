#!/usr/bin/env bash
set -euo pipefail
export P111_RUNTIME="$PWD/src/runtime.sh"
source "$P111_RUNTIME"
wait_ready() {
  local file="$1"
  local phase="$2"
  for ((i=0; i<900; i++)); do
    [[ -s "$file" ]] && return 0
    if grep -q 'Traceback (most recent call last)' "logs/${phase}_gpu.log" "logs/${phase}_p96.log" "logs/${phase}_p0.log" "logs/${phase}_alignn.log" 2>/dev/null; then return 3; fi
    sleep 4
  done
  return 5
}
wait_ready data/pilot/evaluation/work/p0/receipt.json pilot
wait_ready data/pilot/evaluation/work/alignn/receipt.json pilot
"$PY111" -u src/metrics111.py pilot >logs/pilot_metrics.log 2>&1
"$PY111" -u src/select111.py pilot >logs/pilot_gate.log 2>&1
sha256sum -c manifests/run_lock.sha256
"$PY111" -u src/lease111.py validation >logs/validation_lease.log 2>&1
bash src/evaluate111.sh validation >logs/validation_eval.log 2>&1
"$PY111" -u src/metrics111.py validation >logs/validation_metrics.log 2>&1
"$PY111" -u src/select111.py validation >logs/validation_lock.log 2>&1
sha256sum manifests/validation_lock.json >manifests/validation_lock.sha256
sha256sum -c manifests/selector_sources.sha256
"$PY111" -u src/lease111.py test >logs/test_lease.log 2>&1
bash src/evaluate111.sh test >logs/test_eval.log 2>&1
"$PY111" -u src/metrics111.py test >logs/test_metrics.log 2>&1
"$PY111" -u src/select111.py test >logs/test_selection.log 2>&1
