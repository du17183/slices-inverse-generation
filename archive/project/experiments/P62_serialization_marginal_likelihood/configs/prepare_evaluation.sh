#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=
sha256sum -c --quiet configs/frozen.sha256
for c in 0 5; do
    test "$(tail -n1 "metrics/train_gpu${c}_lease.tsv" | cut -f6)" = 0
done
grep -q '5 passed' logs/cpu_all_checks.log
test ! -e manifests/generation_lock.json
python -B -u src/generate62.py prepare
sha256sum manifests/generation_lock.json src/generate62.py src/reconstruct62.py src/watch62.py > configs/generation.sha256
