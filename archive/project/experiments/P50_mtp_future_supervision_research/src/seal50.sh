#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source src/env.sh
export CUDA_VISIBLE_DEVICES=''
test -s data/LightMTP_cpu_receipt.json
test -s data/LightMTP_mechanism_ablations.json
test "$(wc -l < logs/LightMTP_cpu_resume_driver.log)" -eq 2
sha256sum --quiet -c LightMTP/attempt_002_cpu/frozen_gpu_inputs.sha256
for stage in TOP MuToR LightMTP; do
    sha256sum --quiet -c "config/${stage}_execution.sha256"
done
"$P50_PY" src/verify50.py
"$P50_PY" src/rank50.py
"$P50_PY" src/final_report50.py
"$P50_PY" src/archive50.py --hash
sha256sum SHA256SUMS
