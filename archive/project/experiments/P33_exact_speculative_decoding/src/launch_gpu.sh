#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P33"
test "$(hostname -s)" = compute-1
test -s data/cpu_gate.json
sha256sum -c config/protocol.sha256
sha256sum -c config/cpu_gate.sha256
"$P33_PY" -c 'import json; d=json.load(open("data/cpu_gate.json")); assert d["passed"] and d["resources_admitted"]'
(set -C; : >logs/pilot_resource.log)
exec >>logs/pilot_resource.log 2>&1
echo "$(date -Is) P33 pilot"
exec 9>"$P33/runtime/gpu.lock"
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
timeout --signal=TERM --kill-after=5s 900s "$P33_PY" -u src/pilot33.py "$uuid"
