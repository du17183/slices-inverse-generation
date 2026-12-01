#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 MKL_DYNAMIC=FALSE
for i in $(seq 1 120); do
  if [ -s configs/split_manifest_v2.json ] && [ -s results/p15/checker_unit_tests.csv ]; then
    sha256sum configs/split_manifest_v2.json configs/{train,val,test}.csv >configs/split_SHA256SUMS
    set +e
    /usr/bin/time -v -o logs/B_clean_time.log taskset -c 0-23 "$PY" -u -B src/experimental/train_clean_cpu.py \
      --source "$parent/upstream/MatterGPT/1_train_generate" --split configs --out results/p15/clean_baseline --threads 24
    status=$?
    echo "$status" >logs/B_clean_exit.txt
    exit "$status"
  fi
  sleep 2
done
echo 'split or A check incomplete'
exit 65
