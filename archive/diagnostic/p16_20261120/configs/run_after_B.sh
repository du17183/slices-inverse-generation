#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
echo "$$" >logs/post_B_pipeline.pid
sha256sum configs/B_C_decision_rules.md src/{evaluate_phase,report_bc,geometry_stages,train_seed}.py >configs/phase_logic_SHA256SUMS
for n in $(seq 1 1000); do
 [ ! -f logs/B_cpu_exit.txt ] || break
 sleep 4
done
test "$(cat logs/B_cpu_exit.txt)" -eq 0
"$PY" -u -B src/report_bc.py B
bash configs/gpu_run.sh C
"$PY" -u -B src/summarize_training.py
bash configs/cpu_eval.sh C
"$PY" -u -B src/report_bc.py C
set +e
PYTHONPATH="$p16/runtime/patched/src:$PYTHONPATH" "$PY" -u -B src/geometry_stages.py
code=$?
set -e
echo "$code" >logs/D_exit.txt
exit "$code"
