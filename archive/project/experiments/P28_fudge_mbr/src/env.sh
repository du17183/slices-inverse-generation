#!/bin/bash
P28="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(cd "$P28/../.." && pwd -P)"
P27="$ROOT/experiments/P27_pretrain_transfer"
P26="$ROOT/experiments/P26_dataset_reconstruction"
P28_PY="$ROOT/environment/.venv/bin/python"
P28_ALIGNN="$ROOT/environment/.alignn/bin/python"
export PYTHONPATH="$P28/src:$P27/src:$P26/src:$ROOT/experiments/P24_nlp_training_algorithms/src:$ROOT/experiments/P17_cross_attention/src:$ROOT/p15_20261122/src:$ROOT/experiments/P16_constraint_validation/src:$ROOT/repositories/SLICES-v4.0.2/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="" SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$ROOT/runtime/cache/slices_nequip"
export TMPDIR="$P28/runtime/tmp" XDG_CACHE_HOME="$P28/runtime/cache" CUDA_CACHE_PATH="$P28/runtime/cache/cuda"
export MPLCONFIGDIR="$P28/runtime/cache/mpl" NEQUIP_CACHE_DIR="$P28/runtime/cache/nequip"
export DGLDEFAULTDIR="$P28/runtime/cache/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$NEQUIP_CACHE_DIR" "$DGLDEFAULTDIR"
