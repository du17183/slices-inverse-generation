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
 benchmark) label="benchmark_gpu$card"; cap=440; test "$card" = 0; test -s metrics/p62_reaudit.json;;
 train) label="train_gpu$card"; cap=4350; test -s configs/formal.sha256; sha256sum -c --quiet configs/formal.sha256;;
 generate) label="generate_gpu$card"; cap=2500; test -s manifests/generation_jobs.json;;
 *) exit 2;;
esac
test ! -f "metrics/${label}_lease.tsv"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader -i "$card" > "logs/${label}_resource.txt"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "logs/${label}_resource.txt"
IFS=, read -r num uuid kind free util < "logs/${label}_resource.txt"
uuid="${uuid// /}"
free="${free//[^0-9]/}"
test "$num" = "$card" && test "${kind// /}" = NVIDIAH20 && test "$free" -ge 8192
export CUDA_VISIBLE_DEVICES="$uuid" P63_CARD="$card"
stamp="$(date +%s.%N)"
export P63_STOP_EPOCH="$(( $(date +%s) + cap ))"
case "$phase" in
 benchmark) task=(python -B -u src/train63.py benchmark);;
 train|generate) task=(python -B -u src/queue63.py "$phase" "$card");;
esac
rc=0
timeout -k 8s "${cap}s" "${task[@]}" || rc=$?
printf 'phase\tcard\tuuid\tstart_epoch\tend_epoch\texit\n%s\t%s\t%s\t%s\t%s\t%s\n' "$phase" "$card" "$uuid" "$stamp" "$(date +%s.%N)" "$rc" > "metrics/${label}_lease.tsv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "logs/${label}_release.txt"
exit "$rc"
