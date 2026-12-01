#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env80.sh"
cd "$P80_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
ALIGNN_PY=@WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python

run_phase() {
    local phase="$1" status
    if test -s "$phase/analysis/cpu_receipt.json"; then return; fi
    sha256sum -c --quiet "manifests/${phase}_freeze.sha256"
    test -s "$phase/configs/device_dispatch.json" || "$X76_PY" -u src/dual80.py plan --phase "$phase"
    mapfile -t caps < <(python3 - "$phase" <<'PY'
import json,sys
row=json.load(open(f"{sys.argv[1]}/configs/device_dispatch.json"))
for id_ in ("0","6"): print(row["leases"].get(id_,0))
PY
)
    test "${#caps[@]}" = 2
    printf '%s %s dual evaluation start\n' "$(date -Iseconds)" "$phase"
    gpu_pids=()
    for i in 0 1; do
        card=$((i*6))
        if (( caps[i] > 0 )); then
            bash src/launch_dual80.sh "$card" "${caps[i]}" run --card "$card" --phase "$phase" >> "logs/${phase}_gpu${card}.log" 2>&1 &
            gpu_pids+=("$!")
        fi
    done
    "$X76_PY" -u src/cpu80.py reconstruction "$phase" >> "logs/${phase}_reconstruction.log" 2>&1 & rec=$!
    "$ALIGNN_PY" -u src/cpu80.py alignn "$phase" >> "logs/${phase}_alignn.log" 2>&1 & ali=$!
    status=0
    for gpu in "${gpu_pids[@]}"; do wait "$gpu" || status=$?; done
    if (( status )); then
        kill "$rec" "$ali" 2>/dev/null || true
        wait "$rec" "$ali" 2>/dev/null || true
        return "$status"
    fi
    wait "$rec" || status=$?
    wait "$ali" || status=$?
    (( status == 0 ))
    "$X76_PY" -u src/stats80.py "$phase" >> "logs/${phase}_statistics.log" 2>&1
    printf '%s %s dual evaluation complete\n' "$(date -Iseconds)" "$phase"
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
sha256sum -c --quiet manifests/dual_device_freeze.sha256
test -s manifests/gpu6_parity.json
test -s manifests/gpu0_parity.json || bash src/launch_dual80.sh 0 150 timing --card 0 > logs/gpu0_parity.log 2>&1
test -s manifests/dev_freeze.sha256 || "$X76_PY" -u src/panel80.py dev
run_phase dev
test -s manifests/test_freeze.sha256 || "$X76_PY" -u src/panel80.py test
sha256sum -c --quiet manifests/selection.sha256
run_phase test
test -s manifests/equal_freeze.sha256 || "$X76_PY" -u src/panel80.py equal
run_phase equal
