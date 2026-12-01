#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$P15_DIR"
[[ "$(hostname)" = compute-1 && ("$1" = 3 || "$1" = 4) ]]
gpu="$1"
sha256sum -c --quiet configs/pilot.sha256
sha256sum -c --quiet configs/source.sha256
test -s logs/p14_integrity_before.log
test -s data/audit_summary.json
test -s data/grammar_tests.json
python3 -c 'import json; assert not json.load(open("data/grammar_tests.json"))["rejected"]'
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv > "logs/gpu${gpu}_before.csv"
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "logs/gpu${gpu}_processes_before.csv"
test "$(wc -l < "logs/gpu${gpu}_processes_before.csv")" -eq 1
awk -F, 'NR==2 {if ($4+0!=0) exit 1}' "logs/gpu${gpu}_before.csv"
export CUDA_VISIBLE_DEVICES="$gpu"
TZ=Asia/Shanghai date --iso-8601=ns > "logs/gpu${gpu}_start.txt"
status=0
"$P15_PY" src/infer.py --gpu "$gpu" > "logs/gpu${gpu}_inference.log" 2>&1 || status=$?
TZ=Asia/Shanghai date --iso-8601=ns > "logs/gpu${gpu}_end.txt"
printf '%s\n' "$status" > "logs/gpu${gpu}_status.txt"
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "logs/gpu${gpu}_processes_after.csv"
exit "$status"
