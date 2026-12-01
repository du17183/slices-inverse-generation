#!/usr/bin/env bash
set -euo pipefail
cd @EARLY_EXPERIMENTS_ROOT@/20261120_compute-1_pgcd_amfr_p0
source env.sh
test "$(hostname -s)" = compute-1
test "$#" -eq 3
test -s "$3"
sha256sum --check --quiet audit/pgcd_protocol.sha256
"$PY" -c 'import json; assert json.load(open("pgcd/results/prefix_gate.json"))["gate"]'
uuid="$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)"
test "$uuid" = GPU-REDACTED
test "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -le 5
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then exit 3; fi
export CUDA_VISIBLE_DEVICES=3
if test "$1" = formal; then
    for arm in 0 1 5; do test -s "pgcd/candidates/smoke_B$arm.jsonl"; done
fi
(
  set -o noclobber
  {
    date -Is
    nvidia-smi -i 3 --query-gpu=index,uuid,pci.bus_id,memory.used,utilization.gpu,power.draw --format=csv
    status=0
    /usr/bin/time -v "$PY" -u pgcd/src/run_generate.py --mode "$1" --arm "$2" --author-lock "$3" || status=$?
    echo "process_exit=$status"
    date -Is
    exit "$status"
  } >"pgcd/logs/gpu3_$1_B$2.log" 2>&1
)
