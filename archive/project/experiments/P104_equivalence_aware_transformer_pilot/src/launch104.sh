#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime104.sh
sha256sum -c manifests/P104_preflight.sha256
sha256sum -c manifests/P104_formal_sources.sha256
"$PY104" src/lease.py train 0 > logs/train_supervisor_0.log 2>&1 &
first=$!
"$PY104" src/lease.py train 6 > logs/train_supervisor_6.log 2>&1 &
second=$!
code=0
wait "$first" || code=1
wait "$second" || code=1
if [[ "$code" -ne 0 ]]; then exit 10; fi
"$PY104" src/finish_models.py
sha256sum -c manifests/P104_selected_model_lock.sha256
"$PY104" src/lease.py sample 0 > logs/sample_supervisor_0.log 2>&1 &
first=$!
"$PY104" src/lease.py sample 6 > logs/sample_supervisor_6.log 2>&1 &
second=$!
code=0
wait "$first" || code=1
wait "$second" || code=1
if [[ "$code" -ne 0 ]]; then exit 20; fi
printf '%s\n' 'GPU_PIPELINE_COMPLETE' > manifests/gpu_pipeline_complete.txt
