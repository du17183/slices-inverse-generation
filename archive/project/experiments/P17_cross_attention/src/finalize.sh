#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P17"
export CUDA_VISIBLE_DEVICES=''
while [[ ! -s logs/benchmark_status.txt ]]; do
  if [[ -s logs/formal_exit.txt && "$(cat logs/formal_exit.txt)" != '0 0' ]]; then exit 1; fi
  if [[ -s logs/cpu_exit.txt && "$(cat logs/cpu_exit.txt)" != '0 0' ]]; then exit 1; fi
  sleep 4
done
if [[ ! -s data/final_results.json ]]; then
  "$PY" src/analysis_p17.py > logs/analysis.log 2>&1
fi
"$PY" src/report_p17.py > logs/report.log 2>&1
"$PY" src/verify_p17.py > logs/verification.log 2>&1
for relative in . p15_20261122 experiments/P16_constraint_validation; do
  (
    cd "$ROOT/$relative"
    sha256sum --quiet -c SHA256SUMS
    printf '%s PASS %s files\n' "$relative" "$(wc -l < SHA256SUMS)"
  )
done > logs/history_after.log 2>&1
sha256sum --quiet -c configs/design.sha256
sha256sum --quiet -c configs/formal_training_source.sha256
sha256sum --quiet -c configs/sample_source.sha256
find . -path './runtime' -prune -o -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > runtime/tmp/final_sha256
mv runtime/tmp/final_sha256 SHA256SUMS
sha256sum --quiet -c SHA256SUMS
wc -l SHA256SUMS
cat logs/verification.log logs/history_after.log
