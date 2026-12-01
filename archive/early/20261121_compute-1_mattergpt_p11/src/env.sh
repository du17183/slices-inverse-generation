#!/usr/bin/env bash
p11_home="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
p11_dxl="$(cd "$p11_home/../.." && pwd)"
p11_python="$p11_dxl/alm/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$p11_home/runtime" MPLCONFIGDIR="$p11_home/runtime/mpl" MPLBACKEND=Agg
