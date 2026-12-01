#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P47"
exec 9>"$P47/runtime/gpu_launch.lock"
flock -n 9
sha256sum --quiet -c config/gpu0_shared_ops.sha256
log="$P47/logs/gpu_controller.log"
set +e
"$P47_PY" -u src/gpu0_shared47.py >>"$log" 2>&1 &
proc=$!
for attempt in {1..120}; do
    if [[ -s data/gpu_start.json ]]; then break; fi
    if ! kill -0 "$proc" 2>/dev/null; then
        wait "$proc"
        exit "$?"
    fi
    sleep 1
done
if [[ ! -s data/gpu_start.json ]]; then
    wait "$proc"
    exit "$?"
fi
set -e
src/eval47.sh > logs/reconstruction.log 2>&1 &
cpu=$!
set +e
wait "$proc"
g=$?
wait "$cpu"
c=$?
set -e
if (( g != 0 || c != 0 )); then exit 1; fi
CUDA_VISIBLE_DEVICES='' "$P47_PY" -u src/stats47.py > logs/stats.log 2>&1
CUDA_VISIBLE_DEVICES='' "$P47_PY" -u src/publish47.py --complete > logs/publish.log 2>&1
CUDA_VISIBLE_DEVICES='' "$P47_PY" -u src/check47.py > logs/verification.log 2>&1
{
    printf 'README.md\0'
    find config src data reports runs logs -type f -print0
} | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
sha256sum --quiet -c SHA256SUMS
sha256sum SHA256SUMS > runtime/final_archive_sha256.txt
