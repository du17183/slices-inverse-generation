#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env87.sh"
cd "$P87_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/eval.lock
flock -n 9
sha256sum -c --quiet manifests/protocol.sha256
sha256sum -c --quiet manifests/input_freeze.sha256
sha256sum -c --quiet manifests/evaluation_stage.sha256
"$X76_PY" -u src/eval87.py >>logs/evaluation_driver.log 2>&1
