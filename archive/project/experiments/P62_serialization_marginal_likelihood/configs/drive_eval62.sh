#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
sha256sum -c --quiet configs/generation.sha256
export CUDA_VISIBLE_DEVICES=
python -B -u src/reconstruct62.py > logs/reconstruction.log 2>&1 & rp=$!
bash configs/launch62.sh generate 0 > logs/generation_gpu0.log 2>&1 & p0=$!
bash configs/launch62.sh generate 5 > logs/generation_gpu5.log 2>&1 & p5=$!
e0=0 e5=0 ec=0
wait "$p0" || e0=$?
wait "$p5" || e5=$?
wait "$rp" || ec=$?
echo "$e0 $e5 $ec" > logs/evaluation_exit.txt
test "$e0 $e5 $ec" = "0 0 0"
