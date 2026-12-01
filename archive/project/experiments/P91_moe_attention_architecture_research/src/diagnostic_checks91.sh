#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env91.sh"
cd "$P91_HOME"
"$X76_PY" -u src/native_router_checks91.py
for a in $(cut -f1 configs/component_registry.tsv | tail -n +2); do
    "$X76_PY" -u src/check91.py "$a" > "logs/check_$a.log" 2>&1 &
done
wait
