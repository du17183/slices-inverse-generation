#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
export SLICES_MODEL_CACHE="$P44/runtime/cache/compiled_models"
mkdir -p "$SLICES_MODEL_CACHE"
for src in "$ROOT"/runtime/cache/slices_nequip/*.pth; do
    file="$(basename "$src")"
    if [[ ! -f "$SLICES_MODEL_CACHE/$file" ]]; then
        cp --reflink=auto "$src" "$SLICES_MODEL_CACHE/$file"
    fi
    cmp -s "$src" "$SLICES_MODEL_CACHE/$file"
done
deadline=$((SECONDS+5000))
while [[ ! -f "$P44/data/gpu_receipt.json" ]]; do
    if (( SECONDS >= deadline )); then
        echo "GPU receipt timeout" >&2
        exit 1
    fi
    sleep 3
done
"$P44_PY" -u "$P44/src/endpoints44.py" > "$P44/logs/cpu_endpoints.log" 2>&1
"$P44_PY" -u "$P44/src/stats44.py" > "$P44/logs/cpu_stats.log" 2>&1
