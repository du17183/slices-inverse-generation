p23="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
parent="$(dirname "$p23")"
p16="$parent/p16_20261120"
PY=@WORKSPACE@/alm/.venv/bin/python
export PYTHONPATH="$p23/src:$parent/p22_20261120/src:$parent/p21_20261120/src:$parent/p20_20261120/src:$parent/p19_20261120/src:$parent/p18_20261120/src:$parent/p17_20261120/src:$p16/runtime/patched/src:$p16/src:$parent/p15_20261120/src/experimental:$parent/runtime/deps:$parent/scripts"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu SLICES_CPU_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$p23/runtime/tmp" XDG_CACHE_HOME="$p23/runtime/cache" MPLCONFIGDIR="$p23/runtime/mpl"
export TORCH_HOME="$p23/runtime/cache/torch" SLICES_MODEL_CACHE="$p23/runtime/cache/slices" NEQUIP_CACHE_DIR="$p23/runtime/cache/nequip"
export SLICES_NEQUIP_MODEL_S="$parent/runtime/cache/slices_nequip/NequIP-OAM-S-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
export SLICES_NEQUIP_MODEL_L="$parent/runtime/cache/slices_nequip/NequIP-OAM-L-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
