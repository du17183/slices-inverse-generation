#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/project_env.sh"
cd "$PROJECT_DIR"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu DGLBACKEND=pytorch DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$DGLDEFAULTDIR"
run="$1"
case "$run" in (experiments/*) ;; (*) exit 4 ;; esac
prefix="$(basename "$run")"
test "$(cat "logs/$prefix/status.txt")" = 0
"$PROJECT_PY" scripts/evaluate.py "$run" --workers "${2:-8}" > "logs/$prefix/evaluation.log" 2>&1
"$PROJECT_PY" scripts/property_proxy.py formation_energy_per_atom --run "$run" > "logs/$prefix/proxy_eform.log" 2>&1
environment/.alignn/bin/python scripts/property_proxy.py band_gap --run "$run" > "logs/$prefix/proxy_bandgap.log" 2>&1
test -s "$run/evaluation/evaluation.json"
test -s "$run/evaluation/proxy_formation_energy_per_atom.json"
test -s "$run/evaluation/proxy_band_gap.json"
printf 'PASS\n' > "logs/$prefix/pipeline_status.txt"
