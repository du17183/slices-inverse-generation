#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ROOT="$PWD"
export BANK=@DIAGNOSTIC_ROOT@
export P1=@EARLY_EXPERIMENTS_ROOT@/20261121_compute-1_pgcd_p1
export PYTHONPATH="$BANK/upstream/src:$BANK/runtime/deps:$BANK/p15_20261120/src/experimental:$BANK/p16_20261120/src:$P1/pgcd/src:$ROOT/src"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu SLICES_CPU_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TMPDIR="$ROOT/runtime/tmp" XDG_CACHE_HOME="$ROOT/runtime/cache" MPLCONFIGDIR="$ROOT/runtime/mpl"
PY=@WORKSPACE@/alm/.venv/bin/python
set -o noclobber
"$PY" -u src/check_tokenizer.py >results/tokenizer.log 2>&1
"$PY" -u src/test_common_policy.py >results/prefix_safety.log 2>&1
