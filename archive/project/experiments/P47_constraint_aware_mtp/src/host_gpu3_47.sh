#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P47"
exec 8>"$P47/runtime/gpu3_sidecar.lock"
flock -n 8
"$P47_PY" -u src/gpu3_sampler47.py > logs/gpu3_controller.log 2>&1
