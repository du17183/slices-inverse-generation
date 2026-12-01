#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P40_DIR"
test -s data/cpu_gate.json
test "$(hostname)" = compute-1
sha256sum -c config/prereg_SHA256
set -o noclobber
uuid=GPU-REDACTED
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv >logs/gpu_before.csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv >logs/processes_before.csv
test "$(nvidia-smi -i "$uuid" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')" = "3,$uuid,NVIDIAH20,0,0"
if grep -Fq "$uuid" logs/processes_before.csv; then exit 30; fi
export CUDA_VISIBLE_DEVICES="$uuid"
begin=$(date +%s.%N)
timeout --signal=TERM --kill-after=15 1800 "$P40_PY" src/run40gpu.py "$uuid" >logs/gpu.log 2>&1 || rc=$?
nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv >logs/processes_after.csv
end=$(date +%s.%N)
"$P40_PY" - "${rc:-0}" "$uuid" "$begin" "$end" <<'PY'
from decimal import Decimal
import json
from pathlib import Path
import sys
_,rc,uuid,start,end=sys.argv
held=float(Decimal(end)-Decimal(start))
report=dict(exit=int(rc),uuid=uuid,start=start,end=end,held_s=held,gpu_h=held/3600)
with (Path('data')/'gpu_held.json').open('x') as f:
    json.dump(report,f,indent=2)
print(report)
PY
exit "${rc:-0}"
