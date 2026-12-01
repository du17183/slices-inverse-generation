#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P49"
export CUDA_VISIBLE_DEVICES=''
"$P49_PY" -u src/evaluate49.py > logs/reconstruction49.log 2>&1
for ((waited=0;waited<180;++waited)); do
  [[ -s data/gpu_receipt.json ]] && break
  [[ -s data/gpu_failure.json ]] && exit 1
  sleep 1
done
test -s data/gpu_receipt.json
"$P49_PY" -u src/report49.py > logs/report49.log 2>&1
"$P49_PY" -u src/verify49.py > logs/verified49.log 2>&1
{
  printf 'README.md\0'
  find config data logs reports runs src -type f -print0
} | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
sha256sum --quiet -c SHA256SUMS
sha256sum SHA256SUMS > runtime/final_archive_sha256.txt
