#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P38_DIR"
stage=$1
uuid=GPU-REDACTED
case "$stage" in
    replay) limit=1200
        test -s data/historical_receipt.json
        test -s data/historical_lock.json
        ;;
    intervention) limit=1800
        test -s data/replayed_probability_receipt.json
        test -s data/stage_analysis.json
        sha256sum -c config/intervention_selection_SHA256
        ;;
    *) exit 2 ;;
esac
test "$(hostname)" = compute-1
sha256sum -c config/prereg_SHA256
set -o noclobber
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv >"logs/${stage}_pre_all.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv >"logs/${stage}_pre_processes.csv"
nvidia-smi -i "$uuid" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits >"logs/${stage}_pre_selected.csv"
test "$(tr -d ' ' <"logs/${stage}_pre_selected.csv")" = "3,$uuid,NVIDIAH20,0,0"
if grep -Fq "$uuid" "logs/${stage}_pre_processes.csv"; then exit 30; fi
export CUDA_VISIBLE_DEVICES="$uuid"
start=$(date +%s.%N)
unset -v rc
timeout --signal=TERM --kill-after=15 "$limit" "$P38_PY" "src/${stage}38.py" "$uuid" >"logs/${stage}_gpu.log" 2>&1 || rc=$?
nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv >"logs/${stage}_post.csv"
stop=$(date +%s.%N)
export P38_HELD_BEGIN="$start" P38_HELD_END="$stop" P38_STAGE="$stage" P38_RC="${rc:-0}" P38_UUID="$uuid"
"$P38_PY" - <<'PY'
import json,os
from pathlib import Path
from decimal import Decimal
s=os.environ
a=Decimal(s["P38_HELD_END"])-Decimal(s["P38_HELD_BEGIN"])
r=dict(stage=s["P38_STAGE"], exit_code=int(s["P38_RC"]), gpu_uuid=s["P38_UUID"],
       held_s=float(a), gpu_h=float(a/3600), before=s["P38_HELD_BEGIN"],after=s["P38_HELD_END"])
p=Path("data")/f'{r["stage"]}_held.json'
with p.open("x") as f:
    json.dump(r,f,indent=2)
print(r)
PY
exit "${rc:-0}"
