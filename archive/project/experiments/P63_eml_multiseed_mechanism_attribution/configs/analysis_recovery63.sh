#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
test "$(hostname -s)" = compute-2
export CUDA_VISIBLE_DEVICES=
exec 8>".runtime/pipeline.lock"
flock -n 8
test "$(cat logs/generation_batch_exit.txt)" = 'gpu0=0 gpu5=0 cpu=0'
test -s metrics/reconstruction_receipt.json
test ! -e STOP
sha256sum -c --quiet configs/formal.sha256 configs/generation.sha256 configs/evaluation_source.sha256 configs/analysis_recovery.sha256
mkdir analysis_attempt_001
for panel in 101 102 103; do
    if [[ -d "runs/$panel/metrics" ]]; then mv "runs/$panel/metrics" "analysis_attempt_001/$panel"; fi
done
panels=(101 102 103 equal_101 equal_102 equal_103 diagnostic_0000 diagnostic_0500 diagnostic_1000 diagnostic_1500 diagnostic_2000)
b=()
for panel in "${panels[@]}"; do
    python -B -u src/analyze63_v2.py "$panel" > "logs/analysis_v2_${panel}.log" 2>&1 &
    b+=("$!")
    if (( ${#b[@]} == 3 )); then
        for pid in "${b[@]}"; do wait "$pid"; done
        b=()
    fi
done
for pid in "${b[@]}"; do wait "$pid"; done
for panel in 101 102 103; do
    for prev in analysis_attempt_001/"$panel"/matches_*.json; do
        cmp -s "$prev" "runs/$panel/metrics/${prev##*/}"
    done
done
python -B -u src/final63.py > logs/report.log 2>&1
python -B -u src/key_tables63.py > logs/key_tables.log 2>&1
(cd ../P62_serialization_marginal_likelihood && sha256sum -c --quiet configs/frozen.sha256 configs/generation.sha256)
sha256sum -c --quiet configs/formal.sha256 configs/generation.sha256 configs/evaluation_source.sha256 configs/analysis_recovery.sha256
touch logs/pipeline_complete
python -B -u src/hash_tree63.py > .runtime/hash_tree63.log 2>&1
