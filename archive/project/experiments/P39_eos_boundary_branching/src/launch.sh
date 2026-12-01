#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P39_DIR"
split="${1:-pilot_v1}"
seed="${2:-42}"
units="${3:-128}"
stage="${split}_s${seed}"
test -s data/cpu_gate.json
test "$(hostname)" = compute-1
sha256sum -c config/prereg_SHA256
uuid=GPU-REDACTED
set -o noclobber
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv >"logs/${stage}_gpu_pre.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv >"logs/${stage}_process_pre.csv"
test "$(nvidia-smi -i "$uuid" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')" = "3,$uuid,NVIDIAH20,0,0"
if grep -Fq "$uuid" "logs/${stage}_process_pre.csv"; then exit 30; fi
export CUDA_VISIBLE_DEVICES="$uuid"
begin=$(date +%s.%N)
timeout --signal=TERM --kill-after=15 1800 "$P39_PY" src/generate39.py "$uuid" --split "$split" --seed "$seed" --units "$units" >"logs/${stage}_gpu.log" 2>&1 || rc=$?
nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv >"logs/${stage}_process_post.csv"
end=$(date +%s.%N)
"$P39_PY" - "${rc:-0}" "$uuid" "$begin" "$end" "$stage" <<'PY'
from decimal import Decimal
import json
from pathlib import Path
import sys
_,rc,uuid,start,end,stage=sys.argv
held=float(Decimal(end)-Decimal(start))
report=dict(exit=int(rc),uuid=uuid,stage=stage,start=start,end=end,held_s=held,gpu_h=held/3600)
with (Path('data')/(stage+'_held.json')).open('x') as f:
    json.dump(report,f,indent=2)
print(report)
PY
exit "${rc:-0}"
