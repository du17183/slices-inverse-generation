#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$P15_DIR"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu DGLBACKEND=pytorch DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$DGLDEFAULTDIR"
"$P15_PY" src/evaluate_pilot.py > logs/cpu_reconstruction.log 2>&1
env -u PYTHONPATH "$P14_DIR/environment/.alignn/bin/python" src/evaluate_properties.py > logs/cpu_proxy.log 2>&1
