#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
for asset in "$ROOT"/runtime/cache/slices_nequip/*.pth; do
    file="$SLICES_MODEL_CACHE/$(basename "$asset")"
    if [[ ! -f "$file" ]]; then
        cp --reflink=auto "$asset" "$file"
    fi
    cmp -s "$asset" "$file"
done
"$P46_PY" -u "$P46/src/eval46_cpu_resume.py"
