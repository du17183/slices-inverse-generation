#!/usr/bin/env bash
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
export CUDA_VISIBLE_DEVICES=''
stage="$1"
entry="$2"
declare -a workers=()
for i in 0 1 2 3; do
  nice -n 8 "$P14_PY" "$entry" "$i" 4 "${@:3}" > "$P14_ROOT/audit/${stage}_worker_$i.log" 2>&1 &
  workers+=("$!")
done
monitor_pid=''
finish(){
 if [[ -n "$monitor_pid" ]]; then wait "$monitor_pid" || true; fi
}
nice -n 10 "$P14_PY" "$P14_ROOT/src/observe_resources.py" "$stage" "${workers[@]}" &
monitor_pid=$!
rc=0
for p in "${workers[@]}"; do if ! wait "$p"; then rc=1; fi; done
finish
exit "$rc"
