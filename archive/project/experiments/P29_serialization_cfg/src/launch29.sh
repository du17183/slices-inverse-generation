#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P29"
sha256sum --quiet -c config/pilot.sha256
sha256sum --quiet -c config/gpu_inputs.sha256
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits > logs/gpu_precheck_all.csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits > logs/gpu_precheck_processes.csv
card=$(awk -F', *' '$2=="NVIDIA H20" && $4==0 && $5==0 {print $1}' logs/gpu_precheck_all.csv | head -n1)
test -n "$card"
query=$(nvidia-smi -i "$card" --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
printf '%s\n' "$query" > logs/gpu_start.txt
IFS=, read -r actual name uuid used util <<< "$query"
name="${name# }"; uuid="${uuid# }"; used="${used# }"; util="${util# }"
[[ "$actual" == "$card" && "$name" == "NVIDIA H20" && "$used" == "0" && "$util" == "0" ]]
! grep -Fq "$uuid" logs/gpu_precheck_processes.csv
finish() {
  rc=$?
  trap - EXIT
  nvidia-smi -i "$card" --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits > logs/gpu_end.txt
  nvidia-smi -i "$card" --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits > logs/gpu_end_processes.csv
  printf '%s\n' "$rc" > logs/gpu_exit.txt
  exit "$rc"
}
trap finish EXIT
export CUDA_VISIBLE_DEVICES="$uuid"
timeout --signal=TERM --kill-after=10s 1800s "$P29_PY" -u src/run29.py --uuid "$uuid"
