#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/project_env.sh"
cd "$BASE"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu
B=results/baseline
"$PY" -u -B scripts/diagnose_graphs.py --raw "$B/generated_candidates.jsonl" \
  --data upstream/MatterGPT/0_dataset/{train_data,val_data}.csv \
  --vocab "$B/formal_train/model/eform_bandgap_vocab.json" --out "$B/graph_audit"
"$PY" -u -B scripts/compile_reports.py --phase generation --root "$BASE"
