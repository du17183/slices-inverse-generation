#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P46"
exec 9>"$P46/runtime/host_run.lock"
flock -n 9
"$P46_PY" -u src/resume46.py "$1" > logs/gpu_train_resume.log 2>&1
src/eval46.sh > logs/reconstruction_host.log 2>&1 &
cpu=$!
set +e
"$P46_PY" -u src/gpu46.py generate > logs/gpu_generate_host.log 2>&1
gen=$?
set -e
if [[ "$gen" != 0 ]]; then
    echo "P46 generation failed ($gen)"
    if [[ -f data/gpu_generate_no_idle.json ]]; then
        kill -TERM "$cpu" 2>/dev/null || true
    fi
    wait "$cpu" || true
    exit "$gen"
fi
wait "$cpu"
src/finalize46.sh
