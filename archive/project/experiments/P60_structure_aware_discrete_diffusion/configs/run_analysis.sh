#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
test "$(hostname -s)" = compute-2
export CUDA_VISIBLE_DEVICES=
for k in {1..1200}; do
    if test -f metrics/main_reconstruction.json; then break; fi
    test ! -e STOP
    if test -f metrics/generate_gpu_lease.tsv; then
        test "$(tail -n1 metrics/generate_gpu_lease.tsv | awk '{print $NF}')" = 0
    fi
    sleep 2
done
test -f metrics/main_reconstruction.json
timeout 1200s python -B -u src/mask_audit60.py
timeout 1800s python -B -u src/analyze60.py
