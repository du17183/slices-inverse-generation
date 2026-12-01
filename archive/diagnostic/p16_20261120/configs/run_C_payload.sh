#!/usr/bin/env bash
set -euo pipefail
test "$(cat logs/B_cpu_exit.txt)" -eq 0
test -s reports/P16B_budget_reservation.md
mkdir results/p16/C_train results/p16/C_samples
(
 cd "$p15"
 sha256sum -c configs/split_SHA256SUMS
)
for s in 43 44 45; do
 echo "START training $s $(date -Is)"
 "$PY" -u -B src/train_seed.py --source "$parent/upstream/MatterGPT/1_train_generate" --split "$p15/configs" --out "$p16/results/p16/C_train/seed_$s" --threads 2 --seed "$s"
 sha256sum "results/p16/C_train/seed_$s/clean.pt" >"results/p16/C_train/seed_$s/checkpoint.sha256"
 "$PY" -u -B src/sample_p16.py --phase C --train-seed "$s" --checkpoint "$p16/results/p16/C_train/seed_$s/clean.pt" --out "$p16/results/p16/C_samples/seed_$s"
 echo "END seed $s $(date -Is)"
done
