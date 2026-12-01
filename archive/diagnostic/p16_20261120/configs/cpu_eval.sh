#!/usr/bin/env bash
set -euo pipefail
q="$1"
source configs/env.sh
echo "$$" >"logs/${q}_cpu.pid"
export PYTHONPATH="$p16/runtime/patched/src:$PYTHONPATH"
d="$p16/results/p16/${q}_eval"
for n in $(seq 1 2000); do
  [ ! -f "logs/${q}_gpu_exit.txt" ] || break
  sleep 3
done
test "$(cat "logs/${q}_gpu_exit.txt")" -eq 0
set +e
(
 set -e
 "$PY" -u -B src/evaluate_phase.py prepare --phase "$q" --out "$d"
 "$PY" -u -B "$parent/scripts/decode_candidates.py" --graphs "$d/decode_jobs.json" --out "$d/decode" --workers 16
 "$PY" -u -B src/evaluate_phase.py compare --phase "$q" --out "$d"
)
rc=$?
echo "$rc" >"logs/${q}_cpu_exit.txt"
exit "$rc"
