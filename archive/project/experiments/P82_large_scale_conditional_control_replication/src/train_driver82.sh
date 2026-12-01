#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env82.sh"
cd "$P82_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
sha256sum -c --quiet manifests/data_freeze.sha256 manifests/benchmark_source.sha256
wait_both() {
  local status=0
  wait "$1" || status=$?
  wait "$2" || status=$?
  return "$status"
}
if ! test -s manifests/compute_freeze.sha256; then
  bash src/launch82.sh 0 260 train82.py benchmark 0 > logs/benchmark_0.log 2>&1 & a=$!
  bash src/launch82.sh 6 260 train82.py benchmark 6 > logs/benchmark_6.log 2>&1 & b=$!
  wait_both "$a" "$b"
  "$X76_PY" -u src/panels82.py budget
fi
sha256sum -c --quiet manifests/compute_freeze.sha256
cap="$(python3 -c 'import json;print(json.load(open("configs/compute_lock.json"))["train_cap_s"])')"
run_card() {
  local card="$1"
  shift
  for arm in "$@"; do
    if ! test -s "training/$arm/done.json"; then
      printf '%s TRAIN START %s GPU%s\n' "$(date -Iseconds)" "$arm" "$card"
      bash src/launch82.sh "$card" "$cap" train82.py "$arm" >> "logs/train_$arm.log" 2>&1 || return $?
      printf '%s TRAIN COMPLETE %s GPU%s\n' "$(date -Iseconds)" "$arm" "$card"
    fi
  done
}
run_card 0 A2-821 A3-821 A4-821 A2-823 A3-823 A4-823 & a=$!
run_card 6 A2-822 A3-822 A4-822 & b=$!
wait_both "$a" "$b"
printf '%s ALL TRAINING COMPLETE\n' "$(date -Iseconds)" > logs/training_complete.txt
