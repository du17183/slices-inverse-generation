#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "$0")/runtime.sh"
test "$(hostname -s)" = compute-2
stage="$1"
card="$2"
if [[ "$card" != 0 && "$card" != 5 ]]; then exit 2; fi
test ! -f STOP
exec 9>"$P60/.runtime/gpu_local.lock"
flock -n 9
snapshot="logs/${stage}_gpu_resource.txt"
test ! -e "$snapshot"
nvidia-smi -i "$card" --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader > "$snapshot"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "$snapshot"
IFS=, read -r idx uuid name mem util < "$snapshot"
name="${name// /}"
uuid="${uuid// /}"
mem="${mem//[^0-9]/}"
test "$idx" = "$card" && test "$name" = NVIDIAH20 && test "$mem" -ge 10240
export CUDA_VISIBLE_DEVICES="$uuid" P60_PHYSICAL_GPU="$card"
case "$stage" in
  bench) limit=300; args=(src/train60.py bench);;
  train) limit=10800; args=(src/train60.py train);;
  smoke) limit=900; args=(src/generate60.py smoke);;
  generate) limit=9000; args=(src/generate60.py main);;
  *) exit 2;;
esac
# Conservative upper bounds sum to 5.833 GPU hours, including smoke.
start="$(date +%s.%N)"
rc=0
timeout -k 10s "${limit}s" python -B -u "${args[@]}" || rc=$?
end="$(date +%s.%N)"
printf 'stage\tcard\tuuid\tstart_epoch\tend_epoch\texit\n%s\t%s\t%s\t%s\t%s\t%s\n' "$stage" "$card" "$uuid" "$start" "$end" "$rc" > "metrics/${stage}_gpu_lease.tsv"
nvidia-smi -i "$card" --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader > "logs/${stage}_gpu_release.txt"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "logs/${stage}_gpu_release.txt"
exit "$rc"
