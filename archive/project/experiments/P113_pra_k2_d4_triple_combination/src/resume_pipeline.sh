#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime.sh
sha256sum -c manifests/prereg.sha256 manifests/gpu_infrastructure_recovery.sha256
source <(sed -n '/^cpu_eval() {$/,/^}$/p' src/pipeline.sh)
"$PY113" -B -u src/guard_continuation113.py
"$PY113" -B -u src/recovery113.py finish
cpu_eval test
touch logs/raw_pipeline_complete
