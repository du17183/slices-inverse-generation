#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source src/env.sh
export CUDA_VISIBLE_DEVICES=''
sha256sum --quiet -c config/LightMTP_execution.sha256
sha256sum --quiet -c LightMTP/attempt_002_cpu/frozen_gpu_inputs.sha256
date -Is
"$P50_PY" -u src/evaluate50.py LightMTP > logs/LightMTP_cpu_pipeline.log 2>&1
"$P50_PY" -u src/light_driver50.py decision L4 L5 > logs/LightMTP_decision.log 2>&1
"$P50_PY" -u src/ablations50.py LightMTP > logs/light_mechanism_ablations.log 2>&1
sha256sum --quiet -c LightMTP/attempt_002_cpu/frozen_gpu_inputs.sha256
date -Is
