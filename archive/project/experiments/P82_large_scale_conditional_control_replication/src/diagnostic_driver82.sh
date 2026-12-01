#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env82.sh"
cd "$P82_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
for _ in $(seq 1 540); do
  if test -s logs/evaluation_complete.txt; then break; fi
  kill -0 "$(cat logs/eval_driver.pid)" 2>/dev/null || exit 2
  sleep 10
done
test -s logs/evaluation_complete.txt
sha256sum -c --quiet manifests/diagnostic_source.sha256 manifests/heldout_condition_inputs.sha256
bash src/launch82.sh 0 260 diagnose82.py run >> logs/condition_gpu0.log 2>&1 & a=$!
bash src/launch82.sh 6 260 diagnose82.py run >> logs/condition_gpu6.log 2>&1 & b=$!
status=0
wait "$a" || status=$?
wait "$b" || status=$?
(( status == 0 ))
printf '%s DIAGNOSTICS COMPLETE\n' "$(date -Iseconds)" > logs/diagnostics_complete.txt
