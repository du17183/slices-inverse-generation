#!/bin/bash
P25="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT="$(cd "$P25/../.." && pwd -P)"
P25_PY="$PROJECT/environment/.venv/bin/python"
export PYTHONPATH="$P25/src:$PROJECT/experiments/P24_nlp_training_algorithms/src:$PROJECT/experiments/P17_cross_attention/src:$PROJECT/repositories/SLICES-v4.0.2/src:$PROJECT/p15_20261122/src:$PROJECT/experiments/P16_constraint_validation/src:$PROJECT/repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$P25/runtime/cache" TMPDIR="$P25/runtime/tmp" MPLCONFIGDIR="$P25/runtime/cache/mpl"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_CACHE_PATH="$P25/runtime/cache/cuda"
export SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$PROJECT/runtime/cache/slices_nequip"
export NEQUIP_CACHE_DIR="$P25/runtime/cache/nequip" DGLDEFAULTDIR="$P25/runtime/cache/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$DGLDEFAULTDIR"
