#!/bin/bash
P24="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT="$(cd "$P24/../.." && pwd -P)"
P24_PY="$PROJECT/environment/.venv/bin/python"
export PYTHONPATH="$P24/src:$PROJECT/experiments/P17_cross_attention/src:$PROJECT/repositories/SLICES-v4.0.2/src:$PROJECT/p15_20261122/src:$PROJECT/experiments/P16_constraint_validation/src:$PROJECT/repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$P24/runtime/cache" TMPDIR="$P24/runtime/tmp" MPLCONFIGDIR="$P24/runtime/cache/mpl"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_CACHE_PATH="$P24/runtime/cache/cuda"
export SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$PROJECT/runtime/cache/slices_nequip"
export NEQUIP_CACHE_DIR="$P24/runtime/cache/nequip" DGLDEFAULTDIR="$P24/runtime/cache/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$DGLDEFAULTDIR"
