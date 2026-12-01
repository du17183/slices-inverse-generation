#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env88.sh"
cd "$P88_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/matched_train.lock
flock -n 9
for track in protocol dependency_freeze data_freeze training_source pipeline_source; do
    sha256sum -c --quiet "manifests/$track.sha256"
done
if ! test -s manifests/A2_trace_freeze.sha256; then
    "$X76_PY" -u src/plans88.py lock > logs/a2_trace_verify.log 2>&1
fi
make_and_train() {
    local arm="$1" card="$2"
    local rc=0
    if ! test -f "manifests/P88_mask_plan_$arm.sha256"; then
        "$X76_PY" -u src/plans88.py "$arm" >> "logs/plan_$arm.log" 2>&1 || rc=$?
        if test "$rc" != 0; then
            printf '%s\n' "$rc" > "runtime/plan_$arm.exit"
            return "$rc"
        fi
    fi
    if test -f "training/$arm/done.json"; then return; fi
    if test "$card" = 0; then
        while ! test -f runtime/train_K2.exit; do sleep 2; done
    fi
    mkdir -p "training/$arm"
    "$X76_PY" -u src/lease88.py "$card" 650 train "$arm" >> "logs/train_$arm.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "runtime/train_$arm.exit"
    return "$rc"
}
( make_and_train RandomMatched 6 || :; make_and_train StructureAware 6 ) &
west=$!
( make_and_train TypeMatchedRandom 0 || :; make_and_train FixedCoverage 0 ) &
east=$!
rc1=0
rc2=0
wait "$west" || rc1=$?
wait "$east" || rc2=$?
printf '%s %s\n' "$rc1" "$rc2"
