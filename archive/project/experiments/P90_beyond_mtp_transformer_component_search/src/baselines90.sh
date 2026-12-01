#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env90.sh"
cd "$P90_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/baselines.lock
flock -n 9
sha256sum -c --quiet manifests/baseline_source.sha256
sha256sum -c --quiet manifests/protocol.sha256
for p in '0 MLE' '6 K2'; do
    read -r card arm <<< "$p"
    (
        rc=0
        "$X76_PY" -u src/lease90.py "$card" 780 train "$arm" > "logs/train_$arm.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "runtime/train_$arm.exit"
    ) &
done
wait
