#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
test "$(hostname -s)" = compute-2
stage="$1"
case "$stage" in develop|layer|formal) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=
sha256sum -c --quiet "configs/$stage.sha256"
python -B -u src/reconstruct64.py "$stage" > "logs/${stage}_reconstruction.log" 2>&1 & cpu=$!
bash configs/launch.sh "$stage" 0 > "logs/${stage}_gpu0.log" 2>&1 & g0=$!
bash configs/launch.sh "$stage" 5 > "logs/${stage}_gpu5.log" 2>&1 & g5=$!
a=0; b=0; c=0
wait "$g0" || a=$?
wait "$g5" || b=$?
if ((a || b)); then printf '%s generation incomplete: %s %s\n' "$stage" "$a" "$b" > STOP_ALL; fi
wait "$cpu" || c=$?
printf 'gpu0=%s gpu5=%s cpu=%s\n' "$a" "$b" "$c" > "logs/${stage}_exit.txt"
(( a == 0 && b == 0 && c == 0 ))
