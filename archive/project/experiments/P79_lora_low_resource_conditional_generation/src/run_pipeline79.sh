#!/usr/bin/env bash
# Start from successfully held GPU training. Stay on compute-2 and seal each phase.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env79.sh"
cd "$P79_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
ALIGNN_PY=@WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python

check_training() {
    python3 - <<'PY'
import json,pathlib,sys
jobs=json.loads(pathlib.Path("logs/gpu_budget.json").read_text())
training=[r for r in jobs if r["work"][0:2]==["train79.py","train"]]
if any(r["status"] not in (0,None) for r in training):
    sys.exit(2)
required=("A1","A2","A3","A4","B3","B4")
if len(training)!=2 or any(r["status"] is None for r in training):
    sys.exit(1)
if not all(pathlib.Path("training",arm,"done.json").is_file() for arm in required):
    sys.exit(2)
PY
}

dispatch() {
    local phase="$1" card="$2"
    mapfile -t locked < <(python3 - "$phase" "$card" <<'PY'
import json,sys
phase,card=sys.argv[1:]
p=json.load(open(f"configs/{phase}_dispatch.json"))
assert p["cases"][card]
print(p["per_card_lease_s"][card])
print(*p["cases"][card],sep="\n")
PY
)
    if (( ${#locked[@]} > 1 )); then
        bash src/launch_gpu79.sh "$card" "${locked[0]}" generate79.py "$phase" "${locked[@]:1}"
    fi
}

run_phase() {
    local phase="$1"
    sha256sum -c --quiet "manifests/${phase}_freeze.sha256"
    if [[ "$phase" == test ]]; then
        sha256sum -c --quiet manifests/selected_steps.sha256
    fi
    printf '%s %s\n' "$(date -Iseconds)" "start $phase" 
    dispatch "$phase" 5 > "logs/${phase}_generation5.log" 2>&1 & g5=$!
    dispatch "$phase" 6 > "logs/${phase}_generation6.log" 2>&1 & g6=$!
    "$X76_PY" -u src/cpu79.py reconstruction "$phase" > "logs/${phase}_reconstruction.log" 2>&1 & rec=$!
    "$ALIGNN_PY" -u src/cpu79.py alignn "$phase" > "logs/${phase}_alignn.log" 2>&1 & ali=$!
    status=0
    wait "$g5" || status=$?
    wait "$g6" || status=$?
    if (( status )); then
        # CPU waiters have consumed all available evidence; retain their receipts.
        kill "$rec" "$ali" 2>/dev/null || true
        wait "$rec" 2>/dev/null || true
        wait "$ali" 2>/dev/null || true
        return "$status"
    fi
    wait "$rec" || status=$?
    wait "$ali" || status=$?
    (( status == 0 ))
    "$X76_PY" -u src/stats79.py "$phase" > "logs/${phase}_statistics.log" 2>&1
    printf '%s %s\n' "$(date -Iseconds)" "complete $phase"
}

case "${1:-full}" in
    full)
        ready=0
        for _ in $(seq 1 180); do
            status=0
            check_training || status=$?
            if (( status == 0 )); then ready=1; break; fi
            if (( status != 1 )); then exit "$status"; fi
            sleep 10
        done
        (( ready == 1 ))
        sha256sum -c --quiet manifests/pre_training.sha256
        sha256sum -c --quiet manifests/evaluation_pipeline.sha256
        "$X76_PY" -u src/panel79.py dev
        run_phase dev
        "$X76_PY" -u src/panel79.py select
        "$X76_PY" -u src/panel79.py test
        run_phase test
        "$X76_PY" -u src/panel79.py comparability
        run_phase comparability
        ;;
    dev|test|comparability)
        sha256sum -c --quiet manifests/evaluation_pipeline.sha256
        run_phase "$1"
        ;;
    *) exit 2 ;;
esac
