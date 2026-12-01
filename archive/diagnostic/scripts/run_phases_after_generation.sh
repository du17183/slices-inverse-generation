#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/project_env.sh"
cd "$BASE"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu
sha256sum -c configs/nequip_SHA256SUMS
for n in $(seq 1 120); do
  if [ -f reports/P2_generation_quality.md ]; then
    bash scripts/run_decode.sh auto 8
    "$PY" -u -B scripts/structure_novelty.py \
      --reference upstream/MatterGPT/0_dataset/cifs_filtered.json \
      --decodes results/baseline/decode_all/decode_progress.jsonl \
      --out results/baseline/structure_quality
    exit
  fi
  sleep 4
done
exit 65
