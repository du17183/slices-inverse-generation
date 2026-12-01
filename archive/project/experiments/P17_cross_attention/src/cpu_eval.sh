#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P17"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu
cp --no-clobber "$ROOT"/runtime/cache/slices_nequip/*.pth "$SLICES_MODEL_CACHE/"
(
  status=0
  "$PY" src/structure_eval.py > logs/structure.log 2>&1 || status=$?
  printf '%s\n' "$status" > logs/structure_status.txt
  exit "$status"
) &
struct=$!
(
  status=0
  env -u PYTHONPATH "$ROOT/environment/.alignn/bin/python" src/property_eval.py > logs/property.log 2>&1 || status=$?
  printf '%s\n' "$status" > logs/property_status.txt
  exit "$status"
) &
prxy=$!
rc_s=0
rc_p=0
wait "$struct" || rc_s=$?
wait "$prxy" || rc_p=$?
printf '%s %s\n' "$rc_s" "$rc_p" > logs/cpu_exit.txt
[[ "$rc_s" == 0 && "$rc_p" == 0 ]]
