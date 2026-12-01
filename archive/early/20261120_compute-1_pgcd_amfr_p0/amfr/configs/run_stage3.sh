#!/usr/bin/env bash
set -euo pipefail
cd @EARLY_EXPERIMENTS_ROOT@/20261120_compute-1_pgcd_amfr_p0
source env.sh
test "$(hostname -s | tr A-Z a-z)" = compute-1
sha256sum --check --quiet audit/frozen_first.sha256 amfr/profiling/gpu_models/SHA256SUMS
uuid="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"
test "$uuid" = GPU-REDACTED
test "$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -le 5
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then exit 3; fi
export CUDA_VISIBLE_DEVICES=4 SLICES_DEVICE=cuda
export SLICES_NEQUIP_MODEL_L="$ROOT/amfr/profiling/gpu_models/OAM-L_h20_torchscript.nequip.pth"
export SLICES_NEQUIP_MODEL_S="$ROOT/amfr/profiling/gpu_models/OAM-S_h20_torchscript.nequip.pth"
if test "$1" = full; then
  "$PY" - <<'PY'
import json
a=[json.loads(line) for line in open("amfr/profiling/smoke_stage3.jsonl")]
assert len(a)==12 and all(row.get("official_split_match") for row in a), "GPU smoke parity gate"
assert sum(1 for _ in open("amfr/profiling/full_stage12.jsonl"))==500
PY
fi
(
  set -o noclobber
  {
    date -Is
    nvidia-smi -i 4 --query-gpu=index,uuid,pci.bus_id,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv
    timeout 60m /usr/bin/time -v "$PY" -u amfr/src/stage3.py "$1"
    status=$?
    date -Is
    exit "$status"
  } >"amfr/logs/stage3_gpu4_$1.log" 2>&1
)
