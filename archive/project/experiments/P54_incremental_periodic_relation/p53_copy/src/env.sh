#!/bin/bash
P53="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(cd "$P53/../../.." && pwd -P)"
export P53 ROOT P53_PY="$ROOT/environment/.venv/bin/python"
export CUDA_VISIBLE_DEVICES="" SLICES_DEVICE=cpu HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$P53/src:$ROOT/repositories/SLICES-v4.0.2/src:$ROOT/p15_20261122/src:$ROOT/experiments/P18_graph_attention_cpu/src:$ROOT/experiments/P30_constrained_curriculum/src"
export TMPDIR="$P53/runtime/tmp" XDG_CACHE_HOME="$P53/runtime/cache" DGLDEFAULTDIR="$P53/runtime/cache/dgl"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" TORCH_HOME="$XDG_CACHE_HOME/torch" SLICES_MODEL_CACHE="$XDG_CACHE_HOME/models"
mkdir -p "$TMPDIR" "$DGLDEFAULTDIR" "$MPLCONFIGDIR" "$TORCH_HOME" "$SLICES_MODEL_CACHE"
