#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env82.sh"
cd "$P82_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
ALIGNN_PY=@WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python
rdy=0
for _ in $(seq 1 540); do
  if test -s logs/training_complete.txt; then rdy=1; break; fi
  if ! kill -0 "$(cat logs/train_driver.pid)" 2>/dev/null; then
    printf '%s Training coordinator terminated without the completion receipt\n' "$(date -Iseconds)"
    exit 2
  fi
  sleep 10
done
(( rdy == 1 ))
sha256sum -c --quiet manifests/{compute_freeze,evaluation_source,benchmark_source}.sha256
run_panel() {
  local phase="$1" status=0
  if test -s "$phase/analysis/cpu_receipt.json"; then return; fi
  if ! test -s "manifests/${phase}_freeze.sha256"; then "$X76_PY" -u src/panels82.py "$phase"; fi
  sha256sum -c --quiet "manifests/${phase}_freeze.sha256"
  cap="$(python3 - "$phase" <<'PY'
import json,math,sys
p=sys.argv[1]
o=json.load(open(f"{p}/configs/cases.json")); c=json.load(open("configs/compute_lock.json"))
def card(q): return q["card"] if p=="dev" else (0 if q["training_seed"] in (0,821) else 6)
for gpu in (0,6):
 n=sum(card(q)==gpu for q in o.values())
 print(math.ceil(110+1.25*n*(c["n"][p]/20*c["per_batch_reserved_s"]+8)) if n else 0)
PY
)"
  readarray -t limits <<< "$cap"
  printf '%s PANEL %s START\n' "$(date -Iseconds)" "$phase"
  ids=()
  for i in 0 1; do
    card=$((i*6)); lim="${limits[$i]}"
    if (( lim > 0 )); then
      log="logs/${phase}_gpu${card}.log"
      bash src/launch82.sh "$card" "$lim" generate82.py "$phase" >> "$log" 2>&1 &
      ids+=("$!")
    fi
  done
  "$X76_PY" -u src/cpu82.py reconstruction "$phase" >> "logs/${phase}_reconstruction.log" 2>&1 & rec=$!
  "$ALIGNN_PY" -u src/cpu82.py alignn "$phase" >> "logs/${phase}_alignn.log" 2>&1 & ali=$!
  for pid in "${ids[@]}"; do wait "$pid" || status=$?; done
  if (( status )); then
    kill "$rec" "$ali" 2>/dev/null || true
    wait "$rec" "$ali" 2>/dev/null || true
    return "$status"
  fi
  wait "$rec" || status=$?
  wait "$ali" || status=$?
  (( status == 0 ))
  "$X76_PY" -u src/stats82.py "$phase" >> "logs/${phase}_statistics.log" 2>&1
  printf '%s PANEL %s COMPLETE\n' "$(date -Iseconds)" "$phase"
}
for phase in dev test energy0 energy1 energy2 matched; do
  run_panel "$phase"
done
printf '%s GENERATION COMPLETE\n' "$(date -Iseconds)" > logs/evaluation_complete.txt
