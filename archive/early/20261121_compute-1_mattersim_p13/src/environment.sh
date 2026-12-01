#!/usr/bin/env bash
P13_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P13_DXL="$(cd "$P13_ROOT/../.." && pwd -P)"
P13_PY="$P13_DXL/alm/.venv/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$P13_ROOT/runtime/tmp" XDG_CACHE_HOME="$P13_ROOT/runtime/cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$P13_ROOT/runtime/cache/torch"
export CUDA_CACHE_PATH="$P13_ROOT/runtime/cache/cuda"
export TRITON_CACHE_DIR="$P13_ROOT/runtime/cache/triton"
export TORCH_EXTENSIONS_DIR="$P13_ROOT/runtime/cache/torch_extensions"
export DGLDEFAULTDIR="$P13_ROOT/runtime/cache/dgl"
export MPLCONFIGDIR="$P13_ROOT/runtime/cache/matplotlib"
export PYTHONPATH="$P13_DXL/slices_baseline_diagnostic_20261120/runtime/deps"
mkdir -p "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$DGLDEFAULTDIR"
