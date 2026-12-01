#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P32"
[[ $(hostname -s) == compute-1 ]]
[[ "$1" =~ ^(pool|pilot)$ ]]
mode=$1
record="$P32/logs/${mode}_resource.log"
(set -C; : > "$record")
exec >>"$record" 2>&1
echo "$(date -Is) $mode P32"
sha256sum -c config/preregistered.sha256
if [[ "$mode" == pilot ]]; then sha256sum -c config/pilot_gate.sha256; fi
exec 9>"$P32/runtime/project_gpu.lock"
flock -n 9
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits
uuid=
for index in 3 4 2 5 6 7 0 1; do
  selection=$(nvidia-smi -i "$index" --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits)
  IFS=',' read -r proposed name memory utilization <<< "$selection"
  if [[ "$name" == " NVIDIA H20" && "$memory" == " 0" && "$utilization" == " 0" ]]; then
    if [[ -z $(nvidia-smi -i "$proposed" --query-compute-apps=pid --format=csv,noheader,nounits) ]]; then
      uuid=$proposed
      break
    fi
  fi
done
[[ -n "$uuid" ]] || { echo "STOP: No idle H20"; exit 78; }
echo "selected $index $uuid"
trap 'echo "$(date -Is) GPU release snapshot"; nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits' EXIT
export CUDA_VISIBLE_DEVICES="$uuid"
export PYTORCH_NVML_BASED_CUDA_CHECK=1
timeout --signal=TERM --kill-after=10s 1800s "$P32_PY" -u "src/mrt_${mode}32.py" "$uuid"
