#!/bin/bash
set -Eeuo pipefail
source "$(dirname "$0")/runtime.sh"
test "$(hostname -s)" = compute-2
test -f metrics/generate_gpu_lease.tsv
test ! -e metrics/profile_gpu_lease.tsv
test ! -f STOP
exec 9>"$P60/.runtime/gpu_local.lock"
flock -n 9
test "$(tail -n1 metrics/generate_gpu_lease.tsv | awk '{print $NF}')" = 0
nvidia-smi -i 0 --query-gpu=index,uuid,name,memory.free --format=csv,noheader > logs/profile_gpu_resource.txt
IFS=, read -r index uuid name mem < logs/profile_gpu_resource.txt
uuid="${uuid// /}"
mem="${mem//[^0-9]/}"
test "$index" = 0 && test "$mem" -ge 10240
export CUDA_VISIBLE_DEVICES="$uuid" P60_PHYSICAL_GPU=0
start="$(date +%s.%N)"
rc=0
timeout -k 10s 270s python -B -u src/profile60.py || rc=$?
end="$(date +%s.%N)"
printf 'stage\tcard\tuuid\tstart_epoch\tend_epoch\texit\nprofile\t0\t%s\t%s\t%s\t%s\n' "$uuid" "$start" "$end" "$rc" > metrics/profile_gpu_lease.tsv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > logs/profile_gpu_release.txt
exit "$rc"
