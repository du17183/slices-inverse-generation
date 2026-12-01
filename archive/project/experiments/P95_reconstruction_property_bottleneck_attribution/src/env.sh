#!/usr/bin/env bash
BASE95=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
EXP95=$(dirname "$BASE95")
PROJECT95=$(dirname "$EXP95")
export CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 SLICES_DEVICE=cpu
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$BASE95/runtime" XDG_CACHE_HOME="$BASE95/runtime/cache" MPLCONFIGDIR="$BASE95/runtime/cache/mpl"
export SLICES_MODEL_CACHE="$BASE95/runtime/cache/nequip"
export PYTHONPATH="$BASE95/src:$PROJECT95/repositories/SLICES-v4.0.2/src:$EXP95/P75_component_aware_reconstruction/src:$EXP95/P74_disconnected_graph_reconstruction_audit/src:$EXP95/P53_periodic_graph_relation_prediction/src:$EXP95/P73_c2_failure_mechanism_audit/src"
export PY95="$PROJECT95/environment/.venv/bin/python"
mkdir -p "$SLICES_MODEL_CACHE" "$MPLCONFIGDIR"
