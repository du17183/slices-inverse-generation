#!/bin/bash
P26="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT="$(cd "$P26/../.." && pwd -P)"
P26_PY="$PROJECT/environment/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$P26/src:$PROJECT/repositories/SLICES-v4.0.2/src:$PROJECT/experiments/P24_nlp_training_algorithms/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$P26/runtime/cache" TMPDIR="$P26/runtime/tmp" MPLCONFIGDIR="$P26/runtime/mpl" MPLBACKEND=Agg
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$MPLCONFIGDIR"
