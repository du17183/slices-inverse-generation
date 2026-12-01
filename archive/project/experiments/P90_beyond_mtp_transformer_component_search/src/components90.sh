#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env90.sh"
cd "$P90_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/components.lock
flock -n 9
for s in protocol baseline_source components_source component_registry; do sha256sum -c --quiet "manifests/$s.sha256"; done
component() {
    local card="$1" a="$2" paper="$3"
    local until=$((SECONDS+600)) rc=0
    if test -s "training/$a/done.json"; then return; fi
    while ! test -s "manifests/cpu/$a.json"; do
        test "$SECONDS" -lt "$until" || { printf '%s\n' "ENGINEERING BLOCKED: CPU receipt not ready" > "runtime/component_$a.status"; return; }
        sleep 2
    done
    if ! grep -Fq '"status": "PASS"' "manifests/cpu/$a.json"; then
        printf '%s\n' "ENGINEERING BLOCKED: CPU gate" > "runtime/component_$a.status"
        return
    fi
    while ! test -s "sources/$paper.txt"; do
        test "$SECONDS" -lt "$until" || { printf '%s\n' "NOT RUN: primary paper body incomplete" > "runtime/component_$a.status"; return; }
        sleep 2
    done
    "$X76_PY" -u src/lease90.py "$card" 1050 train "$a" > "logs/train_$a.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "runtime/train_$a.exit"
    if test "$rc" = 0; then
        printf '%s\n' "TRAINED" > "runtime/component_$a.status"
    else
        printf '%s\n' "ENGINEERING BLOCKED: GPU lease exit $rc" > "runtime/component_$a.status"
    fi
}
lane() {
    local card="$1" method paper
    local t=$((SECONDS+1000))
    local baseline=MLE
    if test "$card" = 6; then baseline=K2; fi
    while ! test -s "runtime/train_$baseline.exit"; do
        test "$SECONDS" -lt "$t" || return 1
        sleep 2
    done
    while read -r method paper; do component "$card" "$method" "$paper"; done < <("$X76_PY" -c 'import csv,sys; from common90 import CARDS; rows=csv.DictReader(open("configs/component_registry.tsv"),delimiter="\t"); print("\n".join(r["method"]+" "+r["paper"] for r in rows if CARDS[r["method"]]==int(sys.argv[1])))' "$card")
}
lane 0 &
a=$!
lane 6 &
b=$!
wait "$a"
wait "$b"
