#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
test "$(hostname -s)" = compute-2
phase="$1"
card="$2"
case "$card" in 0|5) ;; *) exit 2 ;; esac
test ! -e STOP
exec 9>".runtime/card_${card}.lock"
flock -n 9
case "$phase" in
 benchmark) label="benchmark_gpu$card"; cap=400;;
 train) label="train_gpu$card"; cap=4500;;
 generate) label="generate_gpu$card"; cap=2200;;
 *) exit 2;;
esac
test ! -f "metrics/${label}_lease.tsv"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader -i "$card" > "logs/${label}_resource.txt"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "logs/${label}_resource.txt"
IFS=, read -r num uuid kind free util < "logs/${label}_resource.txt"
uuid="${uuid// /}"
free="${free//[^0-9]/}"
test "$num" = "$card" && test "${kind// /}" = NVIDIAH20 && test "$free" -ge 4096
export CUDA_VISIBLE_DEVICES="$uuid" P62_CARD="$card"
stamp="$(date +%s.%N)"
case "$phase" in
 benchmark) task=(python -B -u src/train62.py benchmark "$card");;
 train) task=(bash configs/train_arms.sh "$card");;
 generate) task=(python -B -u src/generate62.py "$card");;
esac
rc=0
timeout -k 8s "${cap}s" "${task[@]}" || rc=$?
printf 'phase\tcard\tuuid\tstart_epoch\tend_epoch\texit\n%s\t%s\t%s\t%s\t%s\t%s\n' "$phase" "$card" "$uuid" "$stamp" "$(date +%s.%N)" "$rc" > "metrics/${label}_lease.tsv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "logs/${label}_release.txt"
exit "$rc"
