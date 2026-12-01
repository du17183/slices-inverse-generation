root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
bank=@DIAGNOSTIC_ROOT@
p1=@EARLY_EXPERIMENTS_ROOT@/20261121_compute-1_pgcd_p1
p2=@EARLY_EXPERIMENTS_ROOT@/20261121_compute-1_pgcd_p2
py=@WORKSPACE@/alm/.venv/bin/python
export P3_ROOT="$root" BANK="$bank" P1="$p1" P2="$p2"
export PYTHONPATH="$bank/upstream/src:$bank/runtime/deps:$bank/p15_20261120/src/experimental:$p1/pgcd/src:$p2/src:$root/pgcd/src"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu SLICES_CPU_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TMPDIR="$root/runtime/tmp" XDG_CACHE_HOME="$root/runtime/cache" MPLCONFIGDIR="$root/runtime/mpl"
