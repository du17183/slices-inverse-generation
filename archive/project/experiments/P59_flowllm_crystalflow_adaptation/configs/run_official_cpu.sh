#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(hostname -s)" = compute-2
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PROJECT_ROOT="$PWD/official_repositories/CrystalFlow" HYDRA_JOBS="$PWD/logs" WANDB_DIR="$PWD/logs" WANDB_MODE=disabled
export MPLCONFIGDIR="$PWD/geometry_pairs/mpl" XDG_CACHE_HOME="$PWD/geometry_pairs/cache" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/official_repositories/flowmm/src:$PWD/official_repositories/riemannian-fm:$PROJECT_ROOT:$PWD/official_repositories/python_compat_v2:$PWD/official_repositories/python_compat"
exec timeout 120 ../../environment/.venv/bin/python -u cpu_tests/official_cpu_smoke.py "$@"
