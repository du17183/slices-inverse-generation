#!/bin/bash
P31="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(cd "$P31/../.." && pwd -P)"
P31_PY="$ROOT/environment/.venv/bin/python"
export PYTHONPATH="$P31/src:$ROOT/experiments/P30_constrained_curriculum/src:$ROOT/experiments/P29_serialization_cfg/src:$ROOT/experiments/P28_fudge_mbr/src:$ROOT/experiments/P27_pretrain_transfer/src:$ROOT/experiments/P26_dataset_reconstruction/src:$ROOT/experiments/P24_nlp_training_algorithms/src:$ROOT/experiments/P17_cross_attention/src:$ROOT/p15_20261122/src:$ROOT/experiments/P16_constraint_validation/src:$ROOT/repositories/SLICES-v4.0.2/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$ROOT/runtime/cache/slices_nequip"
export TMPDIR="$P31/runtime/tmp" XDG_CACHE_HOME="$P31/runtime/cache" CUDA_CACHE_PATH="$P31/runtime/cache/cuda"
export MPLCONFIGDIR="$P31/runtime/cache/mpl" NEQUIP_CACHE_DIR="$P31/runtime/cache/nequip"
export DGLDEFAULTDIR="$P31/runtime/cache/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$NEQUIP_CACHE_DIR" "$DGLDEFAULTDIR"
