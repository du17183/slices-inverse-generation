#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
D="$p15/results/p15"
test -s "$D/clean_baseline/summary.json"
C="$D/rule_comparison"
mkdir "$C"
set +e
(
  set -euo pipefail
  /usr/bin/time -v -o logs/C_generation_time.log taskset -c 0-23 "$PY" -u -B src/experimental/run_rule_generate.py \
    --source "$parent/upstream/MatterGPT/1_train_generate" --checkpoint "$D/clean_baseline/clean.pt" \
    --out "$C/generation" --threads 24
  cp -n "$C/generation/rule_constrained_generation.csv" "$D/rule_constrained_generation.csv"
  "$PY" -u -B src/experimental/evaluate_rule_cohort.py prepare --out "$C" --parent "$parent" --split configs/split_manifest_v2.json
  "$PY" -u -B "$parent/scripts/decode_candidates.py" --graphs "$C/generation_graph_audit.json" --out "$C/decode" --backend auto --workers 8
  "$PY" -u -B src/experimental/evaluate_rule_cohort.py compare --out "$C" --parent "$parent" --split configs/split_manifest_v2.json
  for arm in M0 M1; do
    "$PY" -u -B "$parent/scripts/structure_novelty.py" --reference "$C/train_structure_references.json" \
      --decodes "$C/decode_for_novelty_$arm.jsonl" --out "$C/novelty_$arm"
  done
)
status=$?
echo "$status" >logs/C_exit.txt
exit "$status"
