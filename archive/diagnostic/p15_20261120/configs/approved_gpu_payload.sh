#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
export CUDA_VISIBLE_DEVICES=GPU-REDACTED
export P15_GPU_AUTHORIZED=1
d="$p15/results/p15"
mkdir "$d/rule_comparison_gpu" 
time "$PY" -u -B src/experimental/train_clean_gpu.py \
 --source "$parent/upstream/MatterGPT/1_train_generate" --split configs --out "$d/clean_baseline_gpu" --threads 2 
test -s "$d/clean_baseline_gpu/summary.json"
sha256sum "$d/clean_baseline_gpu/clean.pt" >logs/GPU_clean_weights.sha256
time "$PY" -u -B src/experimental/run_rule_generate_gpu.py \
 --source "$parent/upstream/MatterGPT/1_train_generate" --checkpoint "$d/clean_baseline_gpu/clean.pt" \
 --out "$d/rule_comparison_gpu/generation" --threads 2
