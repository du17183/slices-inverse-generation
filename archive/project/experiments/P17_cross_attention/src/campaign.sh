#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P17"
gpu="$1"
[[ "$(hostname)" == compute-1 && ("$gpu" == 3 || "$gpu" == 4) ]]
[[ "$(cat logs/pilot_gpu_status.txt)" == 0 ]]
sha256sum --quiet -c configs/design.sha256
sha256sum --quiet -c configs/formal_training_source.sha256
export CUDA_VISIBLE_DEVICES="$gpu"
nvidia-smi -i "$gpu" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv > "logs/formal_gpu${gpu}_before.csv"
nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "logs/formal_gpu${gpu}_processes_before.csv"
test "$(wc -l < "logs/formal_gpu${gpu}_processes_before.csv")" -eq 1
awk -F, 'NR==2 {if ($3+0!=0 || $4+0!=0) exit 1}' "logs/formal_gpu${gpu}_before.csv"
date --iso-8601=ns > "logs/formal_gpu${gpu}_start.txt"
cleanup() {
  rc=$?
  date --iso-8601=ns > "logs/formal_gpu${gpu}_end.txt"
  nvidia-smi -i "$gpu" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "logs/formal_gpu${gpu}_processes_after.csv"
  printf '%s\n' "$rc" > "logs/formal_gpu${gpu}_status.txt"
}
trap cleanup EXIT
if [[ "$gpu" == 3 ]]; then
  "$PY" src/sample.py --parity > logs/kv_parity.log 2>&1
else
  while [[ ! -s configs/kv_parity.json ]]; do
    [[ ! -s logs/formal_gpu3_status.txt ]] || exit 1
    sleep 2
  done
fi
groups=(joint:42 joint:43 joint:44 eform:42 eform:43 eform:44 bandgap:42 bandgap:43 bandgap:44)
if [[ "$gpu" == 4 ]]; then
  groups=(bandgap:44 bandgap:43 bandgap:42 eform:44 eform:43 eform:42 joint:44 joint:43 joint:42)
fi
for group in "${groups[@]}"; do
  task="${group%:*}"
  seed="${group#*:}"
  (
    flock -n 9 || exit 0
    [[ ! -s "runs/$task/$seed/group_complete.json" ]] || exit 0
    mkdir -p "runs/$task/$seed"
    printf 'GROUP_START %s GPU%s\n' "$group" "$gpu"
    arms=(M1 M2 M3)
    [[ "$task" != joint ]] || arms+=(M4)
    for arm in "${arms[@]}"; do
      if [[ "$task" == joint && "$seed" == 42 && "$arm" != M4 ]]; then
        test -s "runs/$task/$seed/$arm/training.json"
        continue
      fi
      "$PY" src/train.py "$task" "$seed" "$arm"
    done
    for arm in M0 "${arms[@]}"; do
      "$PY" src/sample.py --task "$task" --seed "$seed" --arm "$arm"
    done
    printf '{"gpu":%s,"status":"complete"}\n' "$gpu" > "runs/$task/$seed/group_complete.json"
    printf 'GROUP_COMPLETE %s GPU%s\n' "$group" "$gpu"
  ) 9>"runtime/$task.$seed.lock"
done
