#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
test "$(hostname -s)" = compute-2
stage="$1"; card="$2"
case "$card" in 0|5) ;; *) exit 2 ;; esac
case "$stage" in
 benchmark) cap=220; test "$card" = 0;;
 develop) cap=1450;;
 layer) cap=280;;
 formal) cap=1580;;
 *) exit 2;;
esac
test ! -e STOP_ALL
exec 9>".runtime/card_$card.lock"
flock -n 9
test ! -e "metrics/${stage}_gpu${card}_lease.tsv"
test "$stage" = benchmark || sha256sum -c --quiet "configs/${stage}.sha256"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader -i "$card" > "logs/${stage}_gpu${card}_resource.txt"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "logs/${stage}_gpu${card}_resource.txt"
IFS=, read -r num uuid kind free util < "logs/${stage}_gpu${card}_resource.txt"
uuid="${uuid// /}"; free="${free//[^0-9]/}"
test "$num" = "$card" && test "${kind// /}" = NVIDIAH20 && test "$free" -ge 4096
export CUDA_VISIBLE_DEVICES="$uuid" P64_CARD="$card"
stamp="$(date +%s.%N)"
export P64_STOP_EPOCH="$(( $(date +%s) + cap ))"
rc=0
timeout -k 7s "${cap}s" python -B -u src/generate64.py "$stage" || rc=$?
printf 'stage\tcard\tuuid\tstart_epoch\tend_epoch\texit\n%s\t%s\t%s\t%s\t%s\t%s\n' "$stage" "$card" "$uuid" "$stamp" "$(date +%s.%N)" "$rc" > "metrics/${stage}_gpu${card}_lease.tsv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "logs/${stage}_gpu${card}_release.txt"
exit "$rc"
