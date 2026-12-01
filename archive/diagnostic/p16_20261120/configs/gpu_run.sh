#!/usr/bin/env bash
set -euo pipefail
p="$1"
shift
source configs/env.sh
test "$(hostname)" = compute-2
test -f reports/P16A_lattice_basis_audit.md
test "$(cat logs/A_exit.txt)" -eq 0
if [ "$p" = C ]; then test -f reports/P16B_budget_reservation.md; fi
echo "$$" >"logs/${p}_GPU.pid"
nvidia-smi -i 0 --query-gpu=uuid,memory.free,name --format=csv,noheader,nounits >"logs/${p}_gpu_initial.csv"
awk -F, '$1=="GPU-REDACTED" && $2>=16384 && $3 ~ /H20/ {ok=1} END{exit !ok}' "logs/${p}_gpu_initial.csv"
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv >"logs/${p}_gpu_before.csv"
(
 while true; do
  date -Is
  nvidia-smi -i 0 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
  nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits
  sleep 5
 done
) >"logs/${p}_gpu_monitor.log" 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
export CUDA_VISIBLE_DEVICES=GPU-REDACTED
date -Is >"logs/${p}_gpu_start.txt"
set +e
if [ "$p" = B ]; then
  "$PY" -u -B src/sample_p16.py --phase B --train-seed 42 \
   --checkpoint "$p15/results/p15/clean_baseline_gpu/clean.pt" --out "$p16/results/p16/B_samples"
else
  export parent p15 p16 PY
  bash configs/run_C_payload.sh
fi
r=$?
set -e
date -Is >"logs/${p}_gpu_end.txt"
echo "$r" >"logs/${p}_gpu_exit.txt"
kill "$monitor" 2>/dev/null || true
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv >"logs/${p}_gpu_after.csv"
exit "$r"
