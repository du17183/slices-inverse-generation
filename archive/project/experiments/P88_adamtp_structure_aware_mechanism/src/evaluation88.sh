#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env88.sh"
cd "$P88_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/evaluation.lock
flock -n 9
for track in protocol dependency_freeze data_freeze training_source pipeline_source evaluation_source A2_trace_freeze; do
    sha256sum -c --quiet "manifests/$track.sha256"
done
"$X76_PY" -u src/evaluate88.py
