#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env80.sh"
cd "$P80_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
for _ in $(seq 1 540); do
    if test -s equal/analysis/cpu_receipt.json; then break; fi
    if ! kill -0 "$(cat logs/evaluation_dual_pipeline.pid)" 2>/dev/null; then
        printf '%s evaluation process is absent before verified completion\n' "$(date -Iseconds)"
        exit 3
    fi
    sleep 10
done
test -s equal/analysis/cpu_receipt.json
{
    date -Iseconds
    hostname
    nvidia-smi --id=0,6 --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu --format=csv
    nvidia-smi --id=0,6 --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
    ps -eo pid,etime,args | awk '/[t]rain80[.]py|[i]nference80[.]py|[l]ease80[.]py|[d]ual80[.]py|[l]ease80_dual[.]py/ {print}'
} > logs/final_gpu_release.txt
"$X76_PY" -u src/verify80.py > logs/integrity.log 2>&1
"$X76_PY" -u src/report80.py > logs/report.log 2>&1
"$X76_PY" -u src/close80.py
sha256sum -c --quiet manifests/training_freeze.sha256
sha256sum -c --quiet manifests/evaluation_pipeline.sha256
sha256sum -c --quiet manifests/dual_device_freeze.sha256
sha256sum -c --quiet manifests/analysis_method_dual.sha256
sha256sum -c --quiet manifests/selection.sha256
for phase in dev test equal; do sha256sum -c --quiet "manifests/${phase}_freeze.sha256"; done
# The separate progress log will be sealed after this process exits.
find . -type f ! -name SHA256SUMS ! -name '*.partial' ! -path './logs/finish.log' -print0 | sort -z | xargs -0 -r -n 100 -P 12 sha256sum > SHA256SUMS.partial
echo "Ready for SHA256SUMS publication"
