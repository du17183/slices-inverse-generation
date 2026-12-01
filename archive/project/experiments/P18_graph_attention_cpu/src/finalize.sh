#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P18"
while [[ ! -s reports/P18_experiment_summary.csv || ! -s data/bias_cost.json || ! -s data/baseline_identity.json ]]; do
  if rg -q Traceback logs/{prepare_probes,probes,cost,baseline_identity}.log 2>/dev/null; then exit 1; fi
  sleep 2
done
"$P18_PY" src/report.py > logs/report.log 2>&1
"$P18_PY" src/verify.py > logs/verification.log 2>&1
for path in . p15_20261122 experiments/P16_constraint_validation experiments/P17_cross_attention; do
 (cd "$P14/$path" && sha256sum --quiet -c SHA256SUMS && printf '%s %s\n' "$path" "$(wc -l < SHA256SUMS)")
done > logs/historical_sha_after.log
cmp logs/historical_sha_before.log logs/historical_sha_after.log
sha256sum --quiet -c configs/preregistered.sha256
find . -path './runtime' -prune -o -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > runtime/tmp/final_sha256
mv runtime/tmp/final_sha256 SHA256SUMS
sha256sum --quiet -c SHA256SUMS
cat data/decision.json logs/verification.log
wc -l SHA256SUMS
