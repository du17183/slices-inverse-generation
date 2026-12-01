#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
status=logs/A_gpu_exit.txt
for ((i=0; i<950; i++)); do
  test ! -f "$status" || break
  sleep 3
done
test "$(cat "$status")" = 0
out=results/p17/A_eval
set +e
(
 set -e
 "$PY" -Bu src/evaluate_reserve.py prepare
 "$PY" -Bu "$parent/scripts/decode_candidates.py" --graphs "$out/decode_jobs.json" --out "$out/decode" --reuse "$out/matched_frozen_decoder_receipts.jsonl" --workers 20
 "$PY" -Bu src/evaluate_reserve.py compare
)
rc=$?
echo "$rc" > logs/A_cpu_exit.txt
exit "$rc"
