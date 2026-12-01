#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P17"
test -s data/cpu_contract.json
test "$(wc -l < logs/history_before.log)" -eq 3
sha256sum -c --quiet configs/design.sha256
[[ "$(hostname)" == compute-1 ]]
gpu=3
export CUDA_VISIBLE_DEVICES="$gpu"
nvidia-smi -i "$gpu" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv > logs/pilot_gpu_before.csv
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > logs/pilot_gpu_processes_before.csv
test "$(wc -l < logs/pilot_gpu_processes_before.csv)" -eq 1
awk -F, 'NR==2 {if ($3+0!=0 || $4+0!=0) exit 1}' logs/pilot_gpu_before.csv
date --iso-8601=ns > logs/pilot_gpu_start.txt
rc=0
for arm in M1 M2 M3; do
  "$PY" src/train.py joint 42 "$arm" >> logs/pilot_gpu.log 2>&1 || { rc=$?; break; }
done
date --iso-8601=ns > logs/pilot_gpu_end.txt
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > logs/pilot_gpu_processes_after.csv
printf '%s\n' "$rc" > logs/pilot_gpu_status.txt
exit "$rc"
