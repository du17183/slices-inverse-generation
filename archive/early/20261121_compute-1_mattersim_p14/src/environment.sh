#!/usr/bin/env bash
P14_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P14_DXL="$(cd "$P14_ROOT/../.." && pwd -P)"
P14_PY="$P14_DXL/alm/.venv/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$P14_ROOT/runtime/tmp" XDG_CACHE_HOME="$P14_ROOT/runtime/cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$P14_ROOT/runtime/cache/torch"
export CUDA_CACHE_PATH="$P14_ROOT/runtime/cache/cuda"
export TRITON_CACHE_DIR="$P14_ROOT/runtime/cache/triton"
export TORCH_EXTENSIONS_DIR="$P14_ROOT/runtime/cache/torch_extensions"
export DGLDEFAULTDIR="$P14_ROOT/runtime/cache/dgl"
export MPLCONFIGDIR="$P14_ROOT/runtime/cache/matplotlib"
export PYTHONPATH="$P14_DXL/slices_baseline_diagnostic_20261120/runtime/deps"
mkdir -p "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$DGLDEFAULTDIR"
