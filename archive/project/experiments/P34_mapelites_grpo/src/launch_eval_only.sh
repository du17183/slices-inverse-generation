#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P34"
test "$(hostname -s)" = compute-1
sha256sum -c config/frozen.sha256
sha256sum -c config/grpo_gate.sha256
sha256sum -c config/grpo_eval_only.sha256
read -r uuid seconds < <("$P34_PY" - <<'PY'
import json
d=json.load(open('data/grpo_eval_only_lock.json'))
p=json.load(open('config/design.json'))
assert not d['optimizer_updates_allowed']
print(d['uuid'],int(p['gpu']['grpo_seconds']-d['prior_host_interval_upper_s'])-15)
PY
)
(( seconds >= 60 ))
(set -C; : > logs/grpo_eval_only_resource.log)
exec >>logs/grpo_eval_only_resource.log 2>&1
echo "$(date -Is) grpo_eval_only"
exec 9>"$P34/runtime/gpu.lock"
flock -n 9
nvidia-smi -i "$uuid" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits
test -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)"
test "$(nvidia-smi -i "$uuid" --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits)" = "NVIDIA H20, 0, 0"
trap 'echo "$(date -Is) GPU release snapshot"; nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits' EXIT
export CUDA_VISIBLE_DEVICES="$uuid" PYTORCH_NVML_BASED_CUDA_CHECK=1
timeout --signal=TERM --kill-after=5s "$seconds" "$P34_PY" -u src/eval_frozen34.py evaluate --uuid "$uuid"
