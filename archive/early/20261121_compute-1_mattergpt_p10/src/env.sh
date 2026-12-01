#!/usr/bin/env bash
p10_home="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
p10_dxl="$(cd "$p10_home/../.." && pwd)"
p10_base="$p10_dxl/slices_baseline_diagnostic_20261120"
p10_python="$p10_dxl/alm/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$p10_home/runtime/mpl"
export PYTHONPATH="$p10_base/runtime/deps:$p10_base/upstream/src:$p10_base/p15_20261120/src/experimental"
