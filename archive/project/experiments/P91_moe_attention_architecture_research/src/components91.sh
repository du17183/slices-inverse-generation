#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env91.sh"
cd "$P91_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/components.lock
flock -n 9
sha256sum -c --quiet manifests/protocol.sha256 manifests/data_freeze.sha256 manifests/component_registry.sha256 manifests/components_source.sha256
one() {
    local card="$1" a="$2" start=$SECONDS rc=0
    if test -s "training/$a/done.json"; then return; fi
    while ! test -f "manifests/cpu/$a.json"; do
        if (( SECONDS-start > 900 )); then
            printf '%s\n' 'CPU contract not available' > "runtime/component_$a.status"
            return
        fi
        sleep 4
    done
    if ! grep -Fq '"status": "PASS"' "manifests/cpu/$a.json"; then
        printf '%s\n' 'ENGINEERING BLOCKED: CPU gate' > "runtime/component_$a.status"
        return
    fi
    "$X76_PY" -u src/lease91.py "$card" 950 train "$a" > "logs/train_$a.log" 2>&1 || rc=$?
    if (( rc )); then
        printf 'ENGINEERING BLOCKED: train exit %s\n' "$rc" > "runtime/component_$a.status"
    else
        printf '%s\n' TRAINED > "runtime/component_$a.status"
    fi
}
lane() {
    local card="$1" base="$2" limit=$((SECONDS+1200)) a
    shift 2
    while ! test -f "runtime/train_$base.exit"; do
        test "$SECONDS" -lt "$limit"
        sleep 3
    done
    test "$(cat "runtime/train_$base.exit")" = 0
    for a in "$@"; do one "$card" "$a"; done
}
lane 0 MLE DenseExperts SwitchMass CausalSoft TalkPostLate &
a=$!
lane 6 K2 SharedResidual DenseWide QKNormLate &
b=$!
wait "$a"
wait "$b"
