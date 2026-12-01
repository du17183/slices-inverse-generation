#!/bin/bash
set -euo pipefail
source @DIAGNOSTIC_ROOT@/scripts/project_env.sh
test "$(hostname -s)" = compute-2
uuid=GPU-REDACTED
export CUDA_VISIBLE_DEVICES="$uuid"
nvidia-smi -i 0 --query-gpu=uuid,memory.free --format=csv,noheader,nounits |
  awk -F, -v u="$uuid" '$1==u && $2+0 >= 16000 {pass=1} END{exit !pass}'
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv > "$BASE/logs/gpu0_initial_processes.csv"
mkdir "$BASE/results/baseline/smoke_train" "$BASE/results/baseline/formal_train"
monitor() {
    while true; do
      date -Iseconds
      nvidia-smi -i 0 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
      nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits
      sleep 4
    done
}
monitor > "$BASE/logs/gpu0_usage.log" 2>&1 &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
run_train() {
  local phase="$1"
  local epochs="$2"
  cd "$BASE/results/baseline/$phase"
  printf 'RUN %s %s\n' "$phase" "$(date -Iseconds)"
  /usr/bin/time -v -o time.txt "$PY" -u -B "$BASE/upstream/MatterGPT/1_train_generate/train.py"     --run_name eform_bandgap --batch_size 36 --max_epochs "$epochs" --n_embd 512 --n_layer 8 --n_head 8     --learning_rate 3.3e-4 --train_dataset "$BASE/upstream/MatterGPT/0_dataset/train_data.csv"     --val_dataset "$BASE/upstream/MatterGPT/0_dataset/val_data.csv" --slices_column_index 0     --prop_column_index_list 1 2 > phase.log 2>&1
  "$PY" -B - <<'PY'
import csv,math
from pathlib import Path
r=list(csv.DictReader(open("train.log")))
assert r and all(math.isfinite(float(x["Train Loss"])) and math.isfinite(float(x["Val Loss"])) for x in r)
assert Path("model/eform_bandgap.pt").stat().st_size>0
PY
  sha256sum model/eform_bandgap* > model.sha256
}
run_train smoke_train 1
"$PY" -u -B "$BASE/scripts/sample_raw.py" --checkpoint "$BASE/results/baseline/smoke_train/model/eform_bandgap.pt"   --out "$BASE/results/baseline/smoke_generated" --smoke > "$BASE/logs/smoke_generation.log" 2>&1
echo "PASS smoke"
run_train formal_train 20
echo "PASS training"
"$PY" -u -B "$BASE/scripts/sample_raw.py" --checkpoint "$BASE/results/baseline/formal_train/model/eform_bandgap.pt"   --out "$BASE/results/baseline" > "$BASE/logs/formal_generation.log" 2>&1
echo "PASS generation"
