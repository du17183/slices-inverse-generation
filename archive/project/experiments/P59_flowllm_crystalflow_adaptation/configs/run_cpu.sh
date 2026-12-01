#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(hostname -s)" = compute-2
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/../../repositories/SLICES-v4.0.2/src:$PWD/cpu_tests"
export SLICES_DEVICE=cpu HF_HUB_OFFLINE=1
export SLICES_MODEL_CACHE="$PWD/geometry_pairs/backend_cache"
export XDG_CACHE_HOME="$PWD/geometry_pairs/cache" MPLCONFIGDIR="$PWD/geometry_pairs/mpl"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$SLICES_MODEL_CACHE"
exec ../../environment/.venv/bin/python -u cpu_tests/pair_audit.py "$@"
