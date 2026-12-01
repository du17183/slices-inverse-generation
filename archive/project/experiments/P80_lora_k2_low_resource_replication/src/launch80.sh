#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env80.sh"
cd "$P80_HOME"
export CUDA_VISIBLE_DEVICES=GPU-REDACTED
test -s manifests/cpu_contract.json
exec "$X76_PY" -u src/lease80.py "$@"
