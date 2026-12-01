#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec >> "$P46/runtime/finalize_stdout.log" 2>&1
export CUDA_VISIBLE_DEVICES=''
start=$(date +%s)
while [[ ! -f "$P46/data/cpu_receipt.json" || ! -f "$P46/data/gpu_generate_receipt.json" ]]; do
  for name in cpu_failure gpu_train_failure gpu_train_no_idle gpu_generate_failure gpu_generate_no_idle; do
    if [[ -f "$P46/data/$name.json" ]]; then
      cat "$P46/data/$name.json"
      exit 1
    fi
  done
  if (( $(date +%s) - start > 12100 )); then
    echo "P46 finalization wait exceeded 12100s"
    exit 1
  fi
  sleep 5
done
cd "$P46"
"$P46_PY" -u src/stats46.py > logs/statistics.log 2>&1 &
stats=$!
"$P46_PY" -u src/novel46.py > logs/novelty_full.log 2>&1 &
novel=$!
wait "$stats"
wait "$novel"
"$P46_PY" -u src/report46.py > logs/report.log 2>&1
"$P46_PY" -u src/check46.py > logs/archive_check.log 2>&1
{
  printf 'README.md\0runtime/edit46.so\0'
  find config src data reports runs logs -type f -print0
} | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS.partial
mv SHA256SUMS.partial SHA256SUMS
sha256sum --quiet -c SHA256SUMS
wc -l SHA256SUMS
sha256sum SHA256SUMS
