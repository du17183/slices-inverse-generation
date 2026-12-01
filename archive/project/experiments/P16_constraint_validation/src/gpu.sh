#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P16"
gpu=$1
[[ "$(hostname)" == compute-1 && ("$gpu" == 3 || "$gpu" == 4) ]]
export CUDA_VISIBLE_DEVICES="$gpu"
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv > "logs/gpu${gpu}_before.csv"
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "logs/gpu${gpu}_processes_before.csv"
test "$(wc -l < "logs/gpu${gpu}_processes_before.csv")" -eq 1
awk -F, 'NR==2 {if ($4+0!=0 || $5+0!=0) exit 1}' "logs/gpu${gpu}_before.csv"
sha256sum --quiet -c configs/design.sha256
sha256sum --quiet -c configs/generation.sha256
date --iso-8601=ns > "logs/gpu${gpu}_start.txt"
status=0
"$P16_PY" src/generate.py --gpu "$gpu" || status=$?
date --iso-8601=ns > "logs/gpu${gpu}_end.txt"
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "logs/gpu${gpu}_processes_after.csv"
printf '%s\n' "$status" > "logs/gpu${gpu}_status.txt"
exit "$status"
