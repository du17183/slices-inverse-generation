#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
start=$(date +%s)
while [[ ! -s "$P46/data/gpu_train_receipt.json" ]]; do
    if [[ -f "$P46/data/gpu_train_failure.json" || -f "$P46/data/gpu_train_no_idle.json" ]]; then
        exit 1
    fi
    if (( $(date +%s) - start >= 10830 )); then
        exit 1
    fi
    sleep 3
done
"$P46_PY" -u "$P46/src/gpu46.py" generate
