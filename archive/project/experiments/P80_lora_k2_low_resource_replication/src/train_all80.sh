#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env80.sh"
cd "$P80_HOME"
test "$(hostname)" = compute-2
sha256sum -c --quiet manifests/training_freeze.sha256
mapfile -t jobs < <(python3 - <<'PY'
import json
x=json.load(open("configs/compute_lock.json"))
for arm in x["train_order"]: print(arm,x["train_caps_by_kind"]["1"+arm[1]])
PY
)
test "${#jobs[@]}" = 9
for job in "${jobs[@]}"; do
    read -r arm cap <<< "$job"
    if test -f "training/$arm/done.json"; then
        continue
    fi
    printf '%s TRAIN %s start\n' "$(date -Iseconds)" "$arm"
    bash src/launch80.sh "$cap" train80.py "$arm" >> "logs/train_$arm.log" 2>&1
    printf '%s TRAIN %s complete\n' "$(date -Iseconds)" "$arm"
done
