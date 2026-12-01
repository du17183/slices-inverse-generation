#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ROOT="$PWD" BANK=@DIAGNOSTIC_ROOT@
export P1=@EARLY_EXPERIMENTS_ROOT@/20261121_compute-1_pgcd_p1
export PYTHONPATH="$BANK/upstream/src:$BANK/runtime/deps:$BANK/p15_20261120/src/experimental:$BANK/p16_20261120/src:$P1/pgcd/src:$ROOT/src"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu SLICES_CPU_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TMPDIR="$ROOT/runtime/tmp" XDG_CACHE_HOME="$ROOT/runtime/cache" MPLCONFIGDIR="$ROOT/runtime/mpl"
case "${1:-all}" in
  all|archive|budget) ;;
  *) exit 2 ;;
esac
set -o noclobber
if [[ "${1:-all}" != budget ]]; then
  @WORKSPACE@/alm/.venv/bin/python -u src/test_archived_cases.py >results/archive.log 2>&1
fi
if [[ "${1:-all}" != archive ]]; then
  @WORKSPACE@/alm/.venv/bin/python -u src/test_budget_factors.py >results/budget_factors.log 2>&1
fi
if [[ "${1:-all}" == all ]]; then
  @WORKSPACE@/alm/.venv/bin/python -u src/test_cif_graph_cases.py >results/cif_graph_cases.log 2>&1
  @WORKSPACE@/alm/.venv/bin/python -u src/test_native_scope.py >results/native_scope.log 2>&1
fi
