#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES='' P47_CPU_REFERENCE=1
cd "$P47"
for attempt in {1..80}; do
    [[ -s data/prefix_receipt.json ]] && break
    sleep 2
done
test -s data/prefix_receipt.json
"$P47_PY" -u src/reference47.py > logs/reference.log 2>&1
"$P47_PY" -u src/diagnose47.py initial > logs/initial_gradients.log 2>&1
