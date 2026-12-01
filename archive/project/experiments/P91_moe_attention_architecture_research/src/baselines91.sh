#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env91.sh"
cd "$P91_HOME"
test "$(hostname)" = compute-2
exec 8>runtime/baselines.lock
flock -n 8
sha256sum -c --quiet manifests/protocol.sha256 manifests/data_freeze.sha256 manifests/baseline_source.sha256
work() {
    local card="$1" arm="$2" rc=0
    if test -s "training/$arm/done.json"; then return; fi
    "$X76_PY" -u src/lease91.py "$card" 950 train "$arm" > "logs/train_$arm.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "runtime/train_$arm.exit"
    return "$rc"
}
work 0 MLE &
a=$!
work 6 K2 &
b=$!
wait "$a"
wait "$b"
