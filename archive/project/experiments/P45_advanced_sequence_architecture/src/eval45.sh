#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
export SLICES_MODEL_CACHE="$P45/runtime/cache/compiled_models"
mkdir -p "$SLICES_MODEL_CACHE"
for src in "$ROOT"/runtime/cache/slices_nequip/*.pth; do
    file="$(basename "$src")"
    if [[ ! -f "$SLICES_MODEL_CACHE/$file" ]]; then
        cp --reflink=auto "$src" "$SLICES_MODEL_CACHE/$file"
    fi
    cmp -s "$src" "$SLICES_MODEL_CACHE/$file"
done
"$P45_PY" -u "$P45/src/eval45.py" "$1"
