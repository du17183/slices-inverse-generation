#!/usr/bin/env bash
set -e -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test "$(hostname)" = compute-2
exec 8>runtime/eval_queue.lock
flock -n 8
end=$((SECONDS+2100))
for arm in AdaMTP MLE K2 RandomMatched TypeMatchedRandom FixedCoverage StructureAware; do
    while ! test -f "runtime/train_$arm.exit"; do
        if test -s "runtime/plan_$arm.exit" && test "$(cat "runtime/plan_$arm.exit")" != 0; then
            if ! kill -0 "$(cat runtime/matched_training.pid)" 2>/dev/null; then
                break
            fi
        fi
        test "$SECONDS" -lt "$end"
        sleep 3
    done
done
exec bash src/evaluation88.sh
