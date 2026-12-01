#!/bin/bash
P27="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT="$(cd "$P27/../.." && pwd -P)"
P26="$PROJECT/experiments/P26_dataset_reconstruction"
P27_PY="$PROJECT/environment/.venv/bin/python"
export PYTHONPATH="$P27/src:$P26/src:$PROJECT/experiments/P25_data_selection_unlikelihood/src:$PROJECT/experiments/P24_nlp_training_algorithms/src:$PROJECT/experiments/P17_cross_attention/src:$PROJECT/p15_20261122/src:$PROJECT/experiments/P16_constraint_validation/src:$PROJECT/repositories/SLICES-v4.0.2/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$PROJECT/runtime/cache/slices_nequip"
export TMPDIR="$P27/runtime/tmp" XDG_CACHE_HOME="$P27/runtime/cache" CUDA_CACHE_PATH="$P27/runtime/cache/cuda"
export MPLCONFIGDIR="$P27/runtime/cache/mpl" NEQUIP_CACHE_DIR="$P27/runtime/cache/nequip"
export DGLDEFAULTDIR="$P27/runtime/cache/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$NEQUIP_CACHE_DIR" "$DGLDEFAULTDIR"
