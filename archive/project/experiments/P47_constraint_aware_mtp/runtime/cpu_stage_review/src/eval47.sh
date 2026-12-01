#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
cd "$P47"
for src in "$ROOT"/runtime/cache/slices_nequip/*.pth; do
    f="$SLICES_MODEL_CACHE/$(basename "$src")"
    cp --reflink=auto "$src" "$f"
    cmp -s "$src" "$f"
done
"$P47_PY" -u src/eval47.py
