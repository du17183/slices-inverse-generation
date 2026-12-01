#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "$0")/runtime.sh"
test "$(hostname -s)" = compute-2
stage="$1"
card="$2"
[[ "$card" == 0 || "$card" == 5 ]]
test ! -f STOP
exec 9>"$P61/.runtime/gpu_stage.lock"
flock -n 9
case "$stage" in
 smoke) limit=420;;
 dev) limit=700;;
 main) limit=2440;;
 *) exit 2;;
esac
test ! -e "metrics/${stage}_lease.tsv"
test ! -e "generation/$stage"
nvidia-smi -i "$card" --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader > "logs/${stage}_resource.txt"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "logs/${stage}_resource.txt"
IFS=, read -r idx uuid name free util < "logs/${stage}_resource.txt"
uuid="${uuid// /}"
name="${name// /}"
free="${free//[^0-9]/}"
test "$idx" = "$card" && test "$name" = NVIDIAH20 && test "$free" -ge 8192
export CUDA_VISIBLE_DEVICES="$uuid" P61_CARD="$card"
start="$(date +%s.%N)"
rc=0
timeout -k 8s "${limit}s" python -B -u src/run61.py "$stage" || rc=$?
end="$(date +%s.%N)"
printf 'phase\tcard\tuuid\tstart_epoch\tend_epoch\texit\n%s\t%s\t%s\t%s\t%s\t%s\n' "$stage" "$card" "$uuid" "$start" "$end" "$rc" > "metrics/${stage}_lease.tsv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "logs/${stage}_release.txt"
exit "$rc"
