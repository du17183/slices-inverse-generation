#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/project_env.sh"
cd "$PROJECT_DIR"
gpu="$1"
shift
[[ "$(hostname)" == compute-1 && ( "$gpu" == 3 || "$gpu" == 4 ) ]]
[[ -f data/metadata/dataset_audit.json ]]
sha256sum --quiet -c configs/v4_source.sha256
sha256sum --quiet -c configs/inputs.sha256
option="$1"
[[ "$option" == --out ]]
output="$2"
audit="$PROJECT_DIR/logs/$(basename "$output")"
mkdir "$audit"
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.used,utilization.gpu,driver_version --format=csv > "$audit/gpu_before.csv"
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "$audit/processes_before.csv"
test "$(wc -l < "$audit/processes_before.csv")" -eq 1
awk -F, 'NR==2 {if ($4+0!=0) exit 1}' "$audit/gpu_before.csv"
export CUDA_VISIBLE_DEVICES="$gpu"
TZ=Asia/Shanghai date --iso-8601=ns > "$audit/start.txt"
status=0
"$PROJECT_PY" scripts/baseline.py "$@" > "$audit/train.log" 2>&1 || status=$?
TZ=Asia/Shanghai date --iso-8601=ns > "$audit/end.txt"
printf '%s\n' "$status" > "$audit/status.txt"
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "$audit/processes_after.csv"
exit "$status"
