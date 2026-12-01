#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env85.sh"
cd "$P85_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/main.lock
flock -n 9
state() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" > runtime/status.partial; mv runtime/status.partial runtime/background_status.txt; }
trap 'rc=$?; if (( rc )); then state STOP "exit=$rc line=$LINENO"; fi' EXIT
printf '%s\n' "$$" > runtime/background.pid
state CPU_PREFLIGHT
if ! test -s manifests/input_identity.json; then "$X76_PY" -u src/prepare85.py >> logs/preparation.log 2>&1; fi
if ! test -s manifests/cpu_check_GatedAttention.json; then "$X76_PY" -u src/validation85.py >>logs/cpu_validation.log 2>&1; fi
sha256sum -c --quiet manifests/user_protocol.sha256
if ! test -s configs/compute_lock.json; then
  state BENCHMARK
  rc=0
  "$X76_PY" -u src/lease85.py 0 300 train85.py benchmark >>logs/benchmark_gpu0.log 2>&1 & id0=$!
  "$X76_PY" -u src/lease85.py 6 300 train85.py benchmark >>logs/benchmark_gpu6.log 2>&1 & id6=$!
  wait "$id0" || rc=$?
  wait "$id6" || rc=$?
  (( rc == 0 ))
  "$X76_PY" -u src/train85.py settle >>logs/budget_plan.log 2>&1
fi
sha256sum -c --quiet manifests/compute_freeze.sha256
train_queue() {
  local card="$1" arm cap
  while read -r arm cap; do
    if test -s "training/$arm/done.json"; then continue; fi
    "$X76_PY" -u src/lease85.py "$card" "$cap" train85.py train "$arm" >>"logs/train_$arm.log" 2>&1
  done < <(python3 - "$card" <<'PY'
import json,sys
p=json.load(open("configs/compute_lock.json"))
a=json.load(open("configs/authorization.json"))
for arm in p["arms"]:
    if a["training_cards"][arm]==int(sys.argv[1]):
        print(arm,p["train_caps_s"][arm])
PY
)
}
state TRAINING
rc=0
train_queue 0 & id0=$!
train_queue 6 & id6=$!
wait "$id0" || rc=$?
wait "$id6" || rc=$?
(( rc == 0 ))
date -Is > logs/training_complete.txt
state TRAINING_COMPLETE
