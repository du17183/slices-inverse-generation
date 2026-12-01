#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
source src/env.sh
export CUDA_VISIBLE_DEVICES=""
[ "$(hostname)" = compute-2 ]
{
  date -Is
  hostname
  nvidia-smi
  nvidia-smi -L
  nvidia-smi pmon -c 1
  lscpu
  free -h
  df -h / @LOCAL_PATH@
} > logs/gpu_preflight.log
"$P52_PY" -u src/gpu52.py smoke
