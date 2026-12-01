#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P16"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu
rc=0
"$P16_PY" src/reconstruct.py > logs/reconstruction.log 2>&1 || rc=$?
printf '%s\n' "$rc" > logs/reconstruction_status.txt
exit "$rc"
