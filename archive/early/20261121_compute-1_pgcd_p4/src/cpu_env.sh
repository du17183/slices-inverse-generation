root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dxl=@WORKSPACE@
bank="$dxl/slices_baseline_diagnostic_20261120"
py="$dxl/alm/.venv/bin/python"
p1="$dxl/experiments/20261121_compute-1_pgcd_p1"
export P4="$root" BANK="$bank" EXP="$dxl/experiments" P1="$p1"
export PYTHONPATH="$root/src:$bank/upstream/src:$bank/runtime/deps:$bank/p15_20261120/src/experimental:$p1/pgcd/src"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu SLICES_CPU_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TMPDIR="$root/runtime/tmp" XDG_CACHE_HOME="$root/runtime/cache" MPLCONFIGDIR="$root/runtime/mpl"
export SLICES_MODEL_CACHE="$root/runtime/cache/slices" NEQUIP_CACHE_DIR="$root/runtime/cache/nequip" TORCH_HOME="$root/runtime/cache/torch"
export SLICES_NEQUIP_MODEL_S="$bank/runtime/cache/slices_nequip/NequIP-OAM-S-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
export SLICES_NEQUIP_MODEL_L="$bank/runtime/cache/slices_nequip/NequIP-OAM-L-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
