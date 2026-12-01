#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env88.sh"
cd "$P88_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/original_train.lock
flock -n 9
test -s manifests/P88_cpu_contract_tests.json
for track in protocol dependency_freeze calibration_source data_freeze training_source; do
    sha256sum -c --quiet "manifests/$track.sha256"
done
p88_train() {
    local card="$1" arm="$2"
    local rc=0
    mkdir -p "training/$arm"
    if test -f "training/$arm/done.json"; then return; fi
    "$X76_PY" -u src/lease88.py "$card" 650 train "$arm" >> "logs/train_$arm.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "runtime/train_$arm.exit"
    return "$rc"
}
p88_train 6 AdaMTP &
ona=$!
( p88_train 0 MLE || :; p88_train 0 K2 ) &
onb=$!
rc1=0
rc2=0
wait "$ona" || rc1=$?
wait "$onb" || rc2=$?
printf '%s %s\n' "$rc1" "$rc2"
