#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P28"
card="$1"
query=$(nvidia-smi -i "$card" --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
printf '%s\n' "$query" > logs/fudge_gpu_start.txt
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits > logs/fudge_gpu_processes_before.txt
IFS=, read -r actual name uuid used util <<< "$query"
name="${name# }"; uuid="${uuid# }"; used="${used# }"; util="${util# }"
[[ "$actual" == "$card" && "$name" == "NVIDIA H20" && "$used" == "0" && "$util" == "0" ]]
! grep -Fq "$uuid" logs/fudge_gpu_processes_before.txt
sha256sum --quiet -c config/fudge_execution.sha256
finish() {
  rc=$?
  trap - EXIT
  nvidia-smi -i "$card" --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits > logs/fudge_gpu_end.txt
  nvidia-smi -i "$card" --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits > logs/fudge_gpu_processes_after.txt
  printf '%s\n' "$rc" > logs/fudge_gpu_exit.txt
  exit "$rc"
}
trap finish EXIT
export CUDA_VISIBLE_DEVICES="$uuid"
timeout --signal=TERM --kill-after=10s 600s "$P28_PY" -u src/fudge28.py --gpu-uuid "$uuid"
