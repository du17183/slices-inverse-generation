#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env82.sh"
cd "$P82_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
for _ in $(seq 1 540); do
  if test -s logs/diagnostics_complete.txt; then break; fi
  kill -0 "$(cat logs/diagnostic_driver.pid)" 2>/dev/null || exit 2
  sleep 10
done
test -s logs/diagnostics_complete.txt
sha256sum -c --quiet manifests/analysis_source.sha256
"$X76_PY" -u src/analysis82.py
"$X76_PY" -u src/report82.py
"$X76_PY" -u src/verify82.py
printf '%s REPORTS COMPLETE\n' "$(date -Iseconds)" > logs/reports_complete.txt
