#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
test "$(hostname)" = compute-2
sha256sum -c configs/GPU_approval_SHA256SUMS
sha256sum -c configs/split_SHA256SUMS
nvidia-smi -i 0 --query-gpu=uuid,memory.free,name --format=csv,noheader,nounits >logs/GPU_resource_initial.csv
awk -F, '$1=="GPU-REDACTED" && $2>=16384 && $3 ~ /H20/ {ok=1} END{exit !ok}' logs/GPU_resource_initial.csv
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv >logs/GPU_processes_before.csv
cpu_pid=$("$PY" -B -c 'import json; print(json.load(open("results/p15/clean_baseline/execution.json"))["PID"])')
if [ -r "/proc/$cpu_pid/cmdline" ]; then
  tr '\000' ' ' <"/proc/$cpu_pid/cmdline" >logs/stopped_own_CPU_command.txt
  grep -Fq 'src/experimental/train_clean_cpu.py' logs/stopped_own_CPU_command.txt
  grep -Fq -- '--out results/p15/clean_baseline --threads 24' logs/stopped_own_CPU_command.txt
  test "$(readlink -f "/proc/$cpu_pid/cwd")" = "$p15/results/p15/clean_baseline"
  kill -TERM "$cpu_pid"
  echo "own CPU training PID $cpu_pid stopped after verified GPU preflight" >>logs/stopped_own_CPU_command.txt
fi
(
  while true; do
    date -Is
    nvidia-smi -i 0 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
    nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits
    sleep 4
  done
) >logs/GPU_monitor.log 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
date -Is >logs/GPU_start.txt
set +e
timeout -s TERM -k 3s 716s bash configs/approved_gpu_payload.sh
status=$?
set -e
date -Is >logs/GPU_end.txt
echo "$status" >logs/GPU_exit.txt
kill "$monitor" 2>/dev/null || true
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv >logs/GPU_processes_after.csv
test "$status" -eq 0
c="$p15/results/p15/rule_comparison_gpu"
d="$p15/results/p15"
cp -n "$c/generation/rule_constrained_generation.csv" "$d/rule_constrained_generation.csv"
set +e
(
  set -euo pipefail
  "$PY" -u -B src/experimental/evaluate_rule_cohort.py prepare --out "$c" --parent "$parent" --split configs/split_manifest_v2.json
  "$PY" -u -B "$parent/scripts/decode_candidates.py" --graphs "$c/generation_graph_audit.json" --out "$c/decode" --backend auto --workers 8
  "$PY" -u -B src/experimental/evaluate_rule_cohort.py compare --out "$c" --parent "$parent" --split configs/split_manifest_v2.json
  for arm in M0 M1; do
    "$PY" -u -B "$parent/scripts/structure_novelty.py" --reference "$c/train_structure_references.json" \
      --decodes "$c/decode_for_novelty_$arm.jsonl" --out "$c/novelty_$arm"
  done
)
end=$?
echo "$end" >logs/C_GPU_CPU_evaluation_exit.txt
exit "$end"
