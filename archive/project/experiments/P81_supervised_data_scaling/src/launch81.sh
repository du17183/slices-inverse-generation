#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env81.sh"
cd "$P81_HOME"
export CUDA_VISIBLE_DEVICES=GPU-REDACTED
test -s manifests/recovery_receipt.json
exec "$X76_PY" -u src/lease81.py "$@"
