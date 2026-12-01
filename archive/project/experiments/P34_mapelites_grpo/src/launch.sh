#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P34"
test "$(hostname -s)" = compute-1
sha256sum -c config/frozen.sha256
mode=$1
case "$mode" in
  map_audit)
    test -s data/map_cpu_gate.json
    sha256sum -c config/map_gate.sha256
    TARGET=src/map_pilot34.py
    LIMIT=1500
    ;;
  grpo)
    test -s data/fresh_reward_gate.json
    test -s data/grpo_math_cpu.json
    sha256sum -c config/grpo_gate.sha256
    TARGET=src/grpo_pilot34.py
    LIMIT=1800
    ;;
  *) exit 64 ;;
esac
(set -C; : >"logs/${mode}_resource.log")
exec >>"logs/${mode}_resource.log" 2>&1
echo "$(date -Is) $mode"
exec 9>"$P34/runtime/gpu.lock"
flock -n 9
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits
uuid=
for index in 3 4 1 2 5 6 7 0; do
  selection=$(nvidia-smi -i "$index" --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits)
  IFS=',' read -r proposed name memory utilization <<< "$selection"
  if [[ "$name" == " NVIDIA H20" && "$memory" == " 0" && "$utilization" == " 0" ]] &&
     [[ -z $(nvidia-smi -i "$proposed" --query-compute-apps=pid --format=csv,noheader,nounits) ]]; then
      uuid=$proposed
      break
  fi
done
[[ -n "$uuid" ]] || { echo "STOP: No idle H20"; exit 78; }
echo "selected $index $uuid"
trap 'echo "$(date -Is) GPU release snapshot"; nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits' EXIT
export CUDA_VISIBLE_DEVICES="$uuid" PYTORCH_NVML_BASED_CUDA_CHECK=1
timeout --signal=TERM --kill-after=5s "$LIMIT" "$P34_PY" -u "$TARGET" "$uuid"
