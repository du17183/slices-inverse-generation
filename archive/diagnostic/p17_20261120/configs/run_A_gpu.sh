#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
sha256sum -c configs/protocol.sha256
sha256sum -c configs/A_input.sha256
uuid=GPU-REDACTED
nvidia-smi -i 0 --query-gpu=uuid,memory.free,name --format=csv,noheader,nounits > logs/A_gpu_initial.csv
awk -F, '$1=="GPU-REDACTED" && $2>=16384 && $3 ~ /H20/ {ok=1} END{exit !ok}' logs/A_gpu_initial.csv
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv > logs/A_gpu_before.csv
echo "$$" > logs/A_gpu.pid
(
 while true; do
  date -Is
  nvidia-smi -i 0 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
  nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits
  sleep 10
 done
) > logs/A_gpu_monitor.log 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
export CUDA_VISIBLE_DEVICES="$uuid"
date -Is > logs/A_gpu_start.txt
set +e
timeout --kill-after=20s 2500s "$PY" -u -B src/sample_reserve.py
rc=$?
set -e
date -Is > logs/A_gpu_end.txt
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv > logs/A_gpu_after.csv
echo "$rc" > logs/A_gpu_exit.txt
exit "$rc"
