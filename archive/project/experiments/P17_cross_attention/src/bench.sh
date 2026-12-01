#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P17"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu
while [[ ! -s logs/cpu_exit.txt ]]; do sleep 4; done
test "$(cat logs/cpu_exit.txt)" = '0 0'
"$PY" src/cpu_benchmark.py > logs/benchmark.log 2>&1
printf '0\n' > logs/benchmark_status.txt
