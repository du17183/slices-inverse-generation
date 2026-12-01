#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/project_env.sh"
cd "$BASE"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu
B=results/baseline
"$PY" -u -B scripts/decode_candidates.py --graphs "$B/graph_audit/generation_diagnostics.json" \
 --ids "$B/graph_audit/pilot_manifest.json" --out "$B/decode_pilot" --backend "${1:?supply backend}" --workers "${2:-8}"
"$PY" -u -B scripts/compile_reports.py --phase pilot --root "$BASE"
"$PY" -u -B scripts/decode_candidates.py --graphs "$B/graph_audit/generation_diagnostics.json" \
 --reuse "$B/decode_pilot/decode_progress.jsonl" --out "$B/decode_all" --backend "$1" --workers "${2:-8}"
"$PY" -u -B scripts/compile_reports.py --phase decode --root "$BASE"
