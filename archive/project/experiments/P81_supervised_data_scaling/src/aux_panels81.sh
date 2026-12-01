#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env81.sh"
cd "$P81_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
ALIGNN_PY=@WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python
parent="$(cat logs/evaluation_pipeline.pid)"
test "$(tr '\000' ' ' < "/proc/$parent/cmdline")" = "bash src/eval_all81.sh "
grep -q 'test evaluation start' logs/evaluation_pipeline.log
test ! -e manifests/matched_freeze.sha256
test ! -e manifests/response_freeze.sha256
sha256sum -c --quiet manifests/{evaluation_pipeline,training_freeze,selection,test_freeze,multi_gpu_amendment}.sha256
kill -STOP "$parent"
trap 'kill -CONT "$parent" 2>/dev/null || true' EXIT
"$X76_PY" -u src/panel81.py matched
"$X76_PY" -u src/panel81.py response

panel() {
    local phase="$1" gpu="$2" cap status=0
    sha256sum -c --quiet "manifests/${phase}_freeze.sha256"
    cap="$(python3 - "$phase" <<'PY'
import json,math,sys
p=sys.argv[1]
b=json.load(open("configs/compute_lock.json"))
n=b["n"][p]; count=len(json.load(open(f"{p}/configs/cases.json")))
print(math.ceil(1.35*count*(n/20*b["batch20_reservation_s"]+9)+110))
PY
)"
    printf '%s %s start on GPU %s\n' "$(date -Iseconds)" "$phase" "$gpu"
    "$X76_PY" -u src/multi_gpu81.py "$gpu" "$phase" "$cap" >> "logs/${phase}_generation.log" 2>&1 & gen=$!
    "$X76_PY" -u src/aux_cpu81.py reconstruction "$phase" >> "logs/${phase}_reconstruction.log" 2>&1 & rec=$!
    "$ALIGNN_PY" -u src/cpu81.py alignn "$phase" >> "logs/${phase}_alignn.log" 2>&1 & ali=$!
    wait "$gen" || status=$?
    if (( status )); then
        kill "$rec" "$ali" 2>/dev/null || true
        wait "$rec" "$ali" 2>/dev/null || true
        return "$status"
    fi
    wait "$rec" || status=$?
    wait "$ali" || status=$?
    (( status == 0 ))
    "$X76_PY" -u src/stats81.py "$phase" >> "logs/${phase}_statistics.log" 2>&1
    printf '%s %s complete on GPU %s\n' "$(date -Iseconds)" "$phase" "$gpu"
}
panel matched 5 & a=$!
panel response 7 & b=$!
status=0
wait "$a" || status=$?
wait "$b" || status=$?
if (( status )); then
    printf '%s auxiliary status %s; preserved outputs\n' "$(date -Iseconds)" "$status"
    exit "$status"
fi
printf '%s auxiliary panels complete; resuming primary coordinator\n' "$(date -Iseconds)"
