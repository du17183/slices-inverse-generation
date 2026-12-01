#!/usr/bin/env bash
p111=$(cd "$(dirname "$P111_RUNTIME")/.." && pwd -P)
p110="$(dirname "$p111")/P110_paired_free_completion"
source <(sed '/^mkdir -p/d; s|^p110=.*|p110="$(dirname "$p111")/P110_paired_free_completion"|' "$p110/src/runtime.sh")
export PY111="$PY110" PYTHONPATH="$p111/src:$PYTHONPATH"
export TMPDIR="$p111/logs/tmp" XDG_CACHE_HOME="$p111/logs/cache" HOME="$p111/logs/home"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" HF_HOME="$XDG_CACHE_HOME/hf"
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$HOME" "$DGLDEFAULTDIR" "$TORCH_HOME" "$SLICES_MODEL_CACHE"
