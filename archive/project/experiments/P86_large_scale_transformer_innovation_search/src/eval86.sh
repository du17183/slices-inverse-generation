#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env86.sh"
cd "$P86_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/evaluation.lock
flock -n 9
state() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" > runtime/eval_status.partial; mv runtime/eval_status.partial runtime/evaluation_status.txt; }
trap 'rc=$?; if (( rc )); then state STOP "exit=$rc line=$LINENO"; fi' EXIT
printf '%s\n' "$$" > runtime/evaluation.pid
state WAIT_TRAINING
for _ in $(seq 1 7200); do
    if test -s logs/training_complete.txt; then break; fi
    if rg -q ' STOP ' runtime/background_status.txt; then exit 3; fi
    sleep 5
done
test -s logs/training_complete.txt
sha256sum -c --quiet manifests/compute_freeze.sha256
sha256sum -c --quiet manifests/evaluation_contract.sha256
sha256sum -c --quiet manifests/allocator_recovery_contract.sha256
panel() {
    local phase="$1" rc=0 rec ali cp0 cp6
    if test -s "$phase/analysis/cpu_receipt.json"; then return; fi
    sha256sum -c --quiet "manifests/${phase}_freeze.sha256"
    state "RUN $phase"
    if ! test -s "$phase/reconstruction/formal_receipt.json"; then
        "$X76_PY" -u src/cpu86.py reconstruction "$phase" >>"logs/${phase}_reconstruction.log" 2>&1 & rec=$!
    fi
    if ! test -s "$phase/evaluators/receipt_86.json"; then
        "$ALIGNN_PY" -u src/cpu86.py alignn "$phase" >>"logs/${phase}_alignn.log" 2>&1 & ali=$!
    fi
    if ! test -s "$phase/generation/complete.txt"; then
        read -r cap0 cap6 <<< "$(python3 - "$phase" <<'PY'
import json,sys,math
phase=sys.argv[1]
plan=json.load(open("configs/compute_lock.json"))
c=json.load(open(f"{phase}/configs/cases.json"))
r=json.load(open(f"{phase}/configs/execution_lock.json"))
per=plan["c0_batch_reserve_s" if phase=="c0" else "c2_batch_reserve_s"]
for card in (0,6):
    count=sum(a["card"]==card for a in c.values())
    print(math.ceil(85+count*(r["requests_per_case"]/20*per+22)) if count else 0,end=" ")
PY
)"
        if (( cap0 > 0 )); then
            "$X76_PY" -u src/lease86.py 0 "$cap0" generate86.py "$phase" >>"logs/${phase}_gpu0.log" 2>&1 & cp0=$!
        fi
        if (( cap6 > 0 )); then
            "$X76_PY" -u src/lease86.py 6 "$cap6" generate86.py "$phase" >>"logs/${phase}_gpu6.log" 2>&1 & cp6=$!
        fi
        if [[ -n "${cp0:-}" ]]; then wait "$cp0" || rc=$?; fi
        if [[ -n "${cp6:-}" ]]; then wait "$cp6" || rc=$?; fi
        if (( rc )); then
            for id in "${rec:-}" "${ali:-}"; do if [[ -n "$id" ]]; then kill "$id" 2>/dev/null || true; wait "$id" || true; fi; done
            return "$rc"
        fi
        date -Is > "$phase/generation/complete.txt"
    fi
    state "CPU $phase"
    if [[ -n "${rec:-}" ]]; then wait "$rec" || rc=$?; fi
    if [[ -n "${ali:-}" ]]; then wait "$ali" || rc=$?; fi
    (( rc == 0 ))
    state "STATISTICS $phase"
    "$X76_PY" -u src/stats86.py "$phase" >> "logs/${phase}_statistics.log" 2>&1
}
"$X76_PY" -u src/panels86.py dev
panel dev
"$X76_PY" -u src/panels86.py test
"$X76_PY" -u src/panels86.py c0
panel test
if test -s manifests/c0_freeze.sha256; then panel c0; fi
state REPORTS
"$X76_PY" -u src/report86.py preliminary >>logs/reports.log 2>&1
if test -s manifests/diag_freeze.sha256; then panel diag; fi
"$X76_PY" -u src/report86.py final >>logs/reports.log 2>&1
state COMPLETE
"$X76_PY" -u src/seal86.py >>logs/seal.log 2>&1
