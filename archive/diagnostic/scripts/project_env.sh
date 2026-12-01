# Common isolated directories. Source from a task script.
BASE=@DIAGNOSTIC_ROOT@
PY=@WORKSPACE@/alm/.venv/bin/python
export TMPDIR="$BASE/runtime/tmp"
export XDG_CACHE_HOME="$BASE/runtime/cache"
export MPLCONFIGDIR="$BASE/runtime/mpl"
export CUDA_CACHE_PATH="$BASE/runtime/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$BASE/runtime/cache/inductor"
export TORCH_EXTENSIONS_DIR="$BASE/runtime/cache/torch_extensions"
export TRITON_CACHE_DIR="$BASE/runtime/cache/triton"
export SLICES_MODEL_CACHE="$BASE/runtime/cache/slices_nequip"
export NEQUIP_CACHE_DIR="$BASE/runtime/cache/nequip"
export TORCH_HOME="$BASE/runtime/cache/torch"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$BASE/runtime/deps:$BASE/upstream/src"
