#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
o="$p15/results/p15"
"$PY" -u -B src/experimental/checker_controls.py prepare --parent "$parent" --out "$o"
"$PY" -u -B "$parent/scripts/decode_candidates.py" --graphs "$o/checker_control_manifest.json" --out "$o/checker_control_decode" --backend auto --workers 4
"$PY" -u -B src/experimental/checker_controls.py compare --parent "$parent" --out "$o"
