#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env81.sh"
cd "$P81_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
ALIGNN_PY=@WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python

one_panel() {
    local phase="$1" cap status=0
    if test -s "$phase/analysis/cpu_receipt.json"; then return; fi
    sha256sum -c --quiet "manifests/${phase}_freeze.sha256"
    cap="$(python3 - "$phase" <<'PY'
import json,math,sys
p=sys.argv[1]
cap=json.load(open("configs/compute_lock.json"))
n=cap["n"][p]
count=len(json.load(open(f"{p}/configs/cases.json")))
print(math.ceil(1.35*count*(n/20*cap["batch20_reservation_s"]+9)+110))
PY
)"
    printf '%s %s evaluation start\n' "$(date -Iseconds)" "$phase"
    bash src/launch81.sh "$cap" inference81.py "$phase" >> "logs/${phase}_generation.log" 2>&1 & gpu=$!
    "$X76_PY" -u src/cpu81.py reconstruction "$phase" >> "logs/${phase}_reconstruction.log" 2>&1 & rec=$!
    "$ALIGNN_PY" -u src/cpu81.py alignn "$phase" >> "logs/${phase}_alignn.log" 2>&1 & ali=$!
    wait "$gpu" || status=$?
    if (( status )); then
        kill "$rec" "$ali" 2>/dev/null || true
        wait "$rec" "$ali" 2>/dev/null || true
        return "$status"
    fi
    wait "$rec" || status=$?
    wait "$ali" || status=$?
    (( status == 0 ))
    "$X76_PY" -u src/stats81.py "$phase" >> "logs/${phase}_statistics.log" 2>&1
    printf '%s %s evaluation complete\n' "$(date -Iseconds)" "$phase"
}
want="$(python3 -c 'import json;print(len(json.load(open("configs/compute_lock.json"))["train_order"]))')"
ready=0
for _ in $(seq 1 540); do
    if test "$(find training -name done.json | wc -l)" -eq "$want" && python3 -c 'import json,sys;sys.exit(any(q["status"] is None for q in json.load(open("logs/gpu_budget.json"))))'; then ready=1; break; fi
    if ! kill -0 "$(cat logs/training_pipeline.pid)" 2>/dev/null; then
        printf '%s Training ended before completion\n' "$(date -Iseconds)"
        exit 2
    fi
    sleep 10
done
(( ready == 1 ))
sha256sum -c --quiet manifests/training_freeze.sha256
sha256sum -c --quiet manifests/evaluation_pipeline.sha256
test -s manifests/dev_freeze.sha256 || "$X76_PY" -u src/panel81.py dev
one_panel dev
test -s manifests/test_freeze.sha256 || "$X76_PY" -u src/panel81.py test
sha256sum -c --quiet manifests/selection.sha256
one_panel test
test -s manifests/matched_freeze.sha256 || "$X76_PY" -u src/panel81.py matched
one_panel matched
test -s manifests/response_freeze.sha256 || "$X76_PY" -u src/panel81.py response
one_panel response
