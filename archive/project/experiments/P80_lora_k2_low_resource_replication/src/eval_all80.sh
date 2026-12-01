#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env80.sh"
cd "$P80_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
ALIGNN_PY=@WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python

run_phase() {
    local phase="$1" cap status
    if test -s "$phase/analysis/cpu_receipt.json"; then return; fi
    sha256sum -c --quiet "manifests/${phase}_freeze.sha256"
    cap="$(python3 - "$phase" <<'PY'
import json,math,sys
name=sys.argv[1]
n=json.load(open(f"{name}/configs/execution_lock.json"))["requests_per_case"]
cases=len(json.load(open(f"{name}/configs/cases.json")))
rate=json.load(open("configs/compute_lock.json"))["generation_batch20_planning_s"]
print(math.ceil(1.4*cases*(rate*n/20+7)+90))
PY
)"
    printf '%s %s evaluation start\n' "$(date -Iseconds)" "$phase"
    bash src/launch80.sh "$cap" inference80.py "$phase" >> "logs/${phase}_generation.log" 2>&1 & gpu=$!
    "$X76_PY" -u src/cpu80.py reconstruction "$phase" >> "logs/${phase}_reconstruction.log" 2>&1 & rec=$!
    "$ALIGNN_PY" -u src/cpu80.py alignn "$phase" >> "logs/${phase}_alignn.log" 2>&1 & ali=$!
    status=0
    wait "$gpu" || status=$?
    if (( status )); then
        kill "$rec" "$ali" 2>/dev/null || true
        wait "$rec" "$ali" 2>/dev/null || true
        return "$status"
    fi
    wait "$rec" || status=$?
    wait "$ali" || status=$?
    (( status == 0 ))
    "$X76_PY" -u src/stats80.py "$phase" >> "logs/${phase}_statistics.log" 2>&1
    printf '%s %s evaluation complete\n' "$(date -Iseconds)" "$phase"
}

ready=0
for _ in $(seq 1 360); do
    if test "$(find training -name done.json | wc -l)" -eq 9 && python3 - <<'PY'
import json,sys
r=json.load(open("logs/gpu_budget.json"))
sys.exit(any(q["status"] is None for q in r))
PY
    then ready=1; break; fi
    if ! kill -0 "$(cat logs/training_pipeline.pid)" 2>/dev/null; then
        printf '%s training ended before all nine arms reached done\n' "$(date -Iseconds)"
        exit 2
    fi
    sleep 10
done
(( ready == 1 ))
sha256sum -c --quiet manifests/training_freeze.sha256
sha256sum -c --quiet manifests/evaluation_pipeline.sha256
test -s manifests/dev_freeze.sha256 || "$X76_PY" -u src/panel80.py dev
run_phase dev
test -s manifests/test_freeze.sha256 || "$X76_PY" -u src/panel80.py test
sha256sum -c --quiet manifests/selection.sha256
run_phase test
test -s manifests/equal_freeze.sha256 || "$X76_PY" -u src/panel80.py equal
run_phase equal
