p20="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
parent="$(dirname "$p20")"
p17="$parent/p17_20261120"
p16="$parent/p16_20261120"
p15="$parent/p15_20261120"
PY=@WORKSPACE@/alm/.venv/bin/python
export PYTHONPATH="$p20/src:$parent/p19_20261120/src:$parent/p18_20261120/src:$p17/src:$p16/runtime/patched/src:$p16/src:$p15/src/experimental:$parent/runtime/deps:$parent/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu
export SLICES_NEQUIP_MODEL_S="$parent/runtime/cache/slices_nequip/NequIP-OAM-S-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
export SLICES_NEQUIP_MODEL_L="$parent/runtime/cache/slices_nequip/NequIP-OAM-L-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
export TMPDIR="$p20/runtime/tmp" XDG_CACHE_HOME="$p20/runtime/cache" MPLCONFIGDIR="$p20/runtime/mpl"
export SLICES_MODEL_CACHE="$p20/runtime/cache/slices" NEQUIP_CACHE_DIR="$p20/runtime/cache/nequip"
export TORCH_HOME="$p20/runtime/cache/torch" CUDA_CACHE_PATH="$p20/runtime/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$p20/runtime/cache/inductor" TORCH_EXTENSIONS_DIR="$p20/runtime/cache/extensions"
export TRITON_CACHE_DIR="$p20/runtime/cache/triton"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
