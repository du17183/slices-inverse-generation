#!/bin/bash
P19="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P14="$(cd "$P19/../.." && pwd -P)"
P19_PY="$P14/environment/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 SLICES_DEVICE=cpu
export PYTHONPATH="$P14/experiments/P18_graph_attention_cpu/src:$P14/p15_20261122/src:$P14/repositories/SLICES-v4.0.2/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg XDG_CACHE_HOME="$P19/runtime/cache" TMPDIR="$P19/runtime/tmp"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip"
mkdir -p "$MPLCONFIGDIR" "$SLICES_MODEL_CACHE"
