#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P47"
exec 8>"$P47/runtime/gpu3_sidecar.lock"
flock -n 8
"$P47_PY" -u src/gpu3_recover47.py > logs/gpu3_recovery_controller.log 2>&1
for i in {1..7200}; do
    [[ -s data/cpu_receipt.json ]] && break
    [[ -f data/cpu_failure.json ]] && exit 1
    sleep 1
done
test -s data/cpu_receipt.json
CUDA_VISIBLE_DEVICES='' "$P47_PY" -u src/stats47.py > logs/stats.log 2>&1
CUDA_VISIBLE_DEVICES='' "$P47_PY" -u src/publish47.py --complete > logs/publish.log 2>&1
CUDA_VISIBLE_DEVICES='' "$P47_PY" -u src/device_report47.py > logs/device_report.log 2>&1
CUDA_VISIBLE_DEVICES='' "$P47_PY" -u src/check47.py > logs/verification.log 2>&1
{
  printf 'README.md\0'
  find config src data reports runs logs -type f -print0
} | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
sha256sum --quiet -c SHA256SUMS
sha256sum SHA256SUMS > runtime/final_archive_sha256.txt
