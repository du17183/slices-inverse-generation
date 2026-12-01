#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P16"
export CUDA_VISIBLE_DEVICES=''
while [[ ! -s logs/gpu_campaign_exit.txt || ! -s logs/cpu_campaign_exit.txt ]]; do
  sleep 3
done
test "$(cat logs/gpu_campaign_exit.txt)" = '0 0'
test "$(cat logs/cpu_campaign_exit.txt)" = '0 0'
if [[ ! -s data/results.json ]]; then
  "$P16_PY" src/analysis.py > logs/analysis.log 2>&1
fi
"$P16_PY" src/report.py > logs/report.log 2>&1
"$P16_PY" src/verify.py > logs/verify.log 2>&1
(
  cd "$P14"
  sha256sum --quiet -c SHA256SUMS
  printf 'PASS %s frozen P14 files\n' "$(wc -l < SHA256SUMS)"
) > logs/p14_integrity_after.log 2>&1
(
  cd "$P14/p15_20261122"
  sha256sum --quiet -c SHA256SUMS
  printf 'PASS %s frozen P15 files\n' "$(wc -l < SHA256SUMS)"
) > logs/p15_integrity_after.log 2>&1
sha256sum --quiet -c configs/design.sha256
sha256sum --quiet -c configs/generation.sha256
find . -path './runtime' -prune -o -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > runtime/tmp/final_sha256
mv runtime/tmp/final_sha256 SHA256SUMS
sha256sum --quiet -c SHA256SUMS
printf 'P16 verified. %s archive files.\n' "$(wc -l < SHA256SUMS)"
cat data/decision.json
