#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
test "$(hostname -s)" = compute-2
export CUDA_VISIBLE_DEVICES=
exec 8>".runtime/pipeline.lock"
flock -n 8
stamp="$(date +%s)"
while [[ ! -s logs/train_batch_exit.txt ]]; do
    test ! -e STOP
    test "$(( $(date +%s) - stamp ))" -lt 4500
    sleep 10
done
test "$(cat logs/train_batch_exit.txt)" = "gpu0=0 gpu5=0"
test ! -e STOP
test -s metrics/reconstruction_smoke.json
test "$(find metrics -maxdepth 1 -name 'train_*.json' | wc -l)" = 18
sha256sum -c --quiet configs/formal.sha256
sha256sum -c --quiet configs/evaluation_source.sha256
python -B -u src/freeze63.py generation > logs/generation_freeze.log 2>&1
(
  if ! python -B -u src/reconstruct63.py > logs/reconstruction.log 2>&1; then
    printf 'CPU reconstruction infrastructure stopped. See logs/reconstruction.log\n' > STOP
    exit 1
  fi
) &
cpu=$!
bash configs/launch63.sh generate 0 > logs/generate_gpu0.log 2>&1 & gpu0=$!
bash configs/launch63.sh generate 5 > logs/generate_gpu5.log 2>&1 & gpu5=$!
r0=0 r5=0 r_cpu=0
wait "$gpu0" || r0=$?
wait "$gpu5" || r5=$?
if (( r0 != 0 || r5 != 0 )); then
    printf 'GPU generation stopped. GPU0=%s GPU5=%s\n' "$r0" "$r5" > STOP
fi
wait "$cpu" || r_cpu=$?
printf 'gpu0=%s gpu5=%s cpu=%s\n' "$r0" "$r5" "$r_cpu" > logs/generation_batch_exit.txt
(( r0 == 0 && r5 == 0 && r_cpu == 0 ))
test ! -e STOP
test -s metrics/reconstruction_receipt.json
panels=(101 102 103 equal_101 equal_102 equal_103 diagnostic_0000 diagnostic_0500 diagnostic_1000 diagnostic_1500 diagnostic_2000)
b=()
for panel in "${panels[@]}"; do
    python -B -u src/analyze63.py "$panel" > "logs/analysis_${panel}.log" 2>&1 &
    b+=("$!")
    if (( ${#b[@]} == 3 )); then
        for pid in "${b[@]}"; do wait "$pid"; done
        b=()
    fi
done
for pid in "${b[@]}"; do wait "$pid"; done
python -B -u src/final63.py > logs/report.log 2>&1
(cd ../P62_serialization_marginal_likelihood && sha256sum -c --quiet configs/frozen.sha256 configs/generation.sha256)
sha256sum -c --quiet configs/formal.sha256 configs/generation.sha256 configs/evaluation_source.sha256
touch logs/pipeline_complete
python -B -u src/hash_tree63.py > .runtime/hash_tree63.log 2>&1
