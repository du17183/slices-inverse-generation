#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env86.sh"
cd "$P86_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/candidate_driver.lock
flock -n 9
printf '%s\n' "$$" > runtime/candidate.pid
state() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" > runtime/background_status.txt; }
trap 'rc=$?; if (( rc )); then state STOP "$rc"; fi' EXIT
state WAIT_CONTROL
for _ in $(seq 1 450); do
    if grep -q ' COMPLETE' runtime/control_status.txt; then break; fi
    if grep -q 'STOP' runtime/control_status.txt; then exit 2; fi
    sleep 5
done
test -s training/MLE/done.json && test -s training/K2/done.json
sha256sum -c --quiet manifests/round1_contract.sha256
run_one() {
  local card="$1" method="$2" folder="candidates/$2" rc=0
  mkdir -p "$folder"
  if test -s "training/$method/done.json"; then return; fi
  if test -s "$folder/status.txt" && grep -q -E 'ENGINEERING BLOCKED|BUDGET OR EXECUTION STOP' "$folder/status.txt"; then return; fi
  printf '%s CPU
' "$(date -Is)" > "$folder/status.txt"
  if ! test -s "manifests/cpu_check_$method.json"; then
    "$X76_PY" -u src/validation86.py "$method" >> "$folder/cpu.log" 2>&1 || rc=$?
  fi
  if (( rc )) || ! grep -q '"status": "PASS"' "manifests/cpu_check_$method.json"; then
    printf '%s ENGINEERING BLOCKED CPU exit=%s
' "$(date -Is)" "$rc" > "$folder/status.txt"
    return
  fi
  printf '%s BENCHMARK
' "$(date -Is)" > "$folder/status.txt"
  if ! test -s "manifests/benchmark_gpu${card}_$method.json"; then
     "$X76_PY" -u src/lease86.py "$card" 195 train86.py benchmark "$method" >>"$folder/smoke_gpu.log" 2>&1 || rc=$?
  fi
  if (( rc )) || ! grep -q '"status": "PASS"' "manifests/benchmark_gpu${card}_$method.json"; then
    printf '%s ENGINEERING BLOCKED H20 exit=%s
' "$(date -Is)" "$rc" > "$folder/status.txt"
    return
  fi
  if [[ "$method" == AdaMTP ]] && ! test -s manifests/adam_entropy.json; then
    "$X76_PY" -u src/lease86.py "$card" 390 entropy86.py >>"$folder/entropy.log" 2>&1 || rc=$?
    if (( rc )); then
      printf '%s BUDGET OR EXECUTION STOP for frozen entropy pass exit=%s
' "$(date -Is)" "$rc" > "$folder/status.txt"
      return
    fi
  fi
  cap="$(python3 - "$card" "$method" <<'PY'
import json,math,sys
device,method=sys.argv[1:]
d=json.load(open(f"manifests/benchmark_gpu{device}_{method}.json"))["arms"][method]
p=math.ceil(200+1.9*d["update_wall_p90"]*2000)
print(min(2200,max(380,p)))
PY
)"
  printf '%s TRAINING %s s hold ceiling
' "$(date -Is)" "$cap" > "$folder/status.txt"
  "$X76_PY" -u src/lease86.py "$card" "$cap" train86.py train "$method" >>"logs/train_$method.log" 2>&1 || rc=$?
  if (( rc )); then
    printf '%s BUDGET OR EXECUTION STOP %s
' "$(date -Is)" "$rc" > "$folder/status.txt"
  else
    printf '%s TRAINED
' "$(date -Is)" > "$folder/status.txt"
  fi
}
queue() {
   local card="$1" method
   while read -r method; do
      run_one "$card" "$method"
   done < <(python3 - "$card" <<'PY'
import json,sys
k=int(sys.argv[1]); a=json.load(open("configs/authorization.json"))["training_cards"]
prior=["AdaMTP","MTPCurriculumForward","MTPCurriculumReverse","FSP","DepthAttention","SATFormer","M3Former","DCA","AttnRes",
       "mHC","HiRes","VWN","Differential","MBF","DyT","xIELU","Engram","HyperConnections","MegaEMA","SquaredReLU"]
for n in prior:
 if a[n]==k: print(n)
PY
)
}
state TRAINING_AND_ENGINEERING
queue 0 & a=$!
queue 6 & b=$!
rc=0
wait "$a" || rc=$?
wait "$b" || rc=$?
(( rc == 0 ))
"$X76_PY" -u src/materialize86.py >>logs/compute.log 2>&1
date -Is > logs/training_complete.txt
state TRAINING_COMPLETE
exec bash src/eval86.sh
