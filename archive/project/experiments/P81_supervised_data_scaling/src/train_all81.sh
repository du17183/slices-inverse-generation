#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env81.sh"
cd "$P81_HOME"
test "$(hostname)" = compute-2
sha256sum -c --quiet manifests/data_freeze.sha256
sha256sum -c --quiet manifests/training_freeze.sha256
mapfile -t jobs < <(python3 - <<'PY'
import json
info=json.load(open("configs/compute_lock.json"))
for k in info["train_order"]:
    print(k,info["train_caps"][k])
PY
)
test "${#jobs[@]}" -ge 4
for j in "${jobs[@]}"; do
    read -r arm cap <<< "$j"
    if test -s "training/$arm/done.json"; then continue; fi
    printf '%s TRAIN %s start\n' "$(date -Iseconds)" "$arm"
    bash src/launch81.sh "$cap" train81.py "$arm" >> "logs/train_${arm}.log" 2>&1
    printf '%s TRAIN %s complete\n' "$(date -Iseconds)" "$arm"
done
