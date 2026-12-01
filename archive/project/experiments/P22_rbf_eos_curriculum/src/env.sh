#!/usr/bin/env bash
P22="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT="$(cd "$P22/../.." && pwd -P)"
P22_PY="$PROJECT/environment/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PROJECT/repositories/SLICES-v4.0.2/src:$PROJECT/repositories/SLICES-v4.0.2/MatterGPT/1_train_generate:$PROJECT/experiments/P18_graph_attention_cpu/src:$PROJECT/p15_20261122/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$P22/runtime/cache" TMPDIR="$P22/runtime/tmp" MPLBACKEND=Agg MPLCONFIGDIR="$P22/runtime/cache/mpl"
mkdir -p "$MPLCONFIGDIR"
