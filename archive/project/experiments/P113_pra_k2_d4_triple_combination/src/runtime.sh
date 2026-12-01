#!/usr/bin/env bash
p113="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
p112="$(dirname "$p113")/P112_algorithm_combination_reva_audit"
source <(sed '/^mkdir -p/d; s|^p112=.*|p112="$(dirname "$p113")/P112_algorithm_combination_reva_audit"|' "$p112/src/runtime.sh")
export PY113="$PY112" PYTHONPATH="$p113/src:$p112/src:$PYTHONPATH" CUDA_VISIBLE_DEVICES=""
export TMPDIR="$p113/logs/tmp" XDG_CACHE_HOME="$p113/logs/cache" HOME="$p113/logs/home"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" HF_HOME="$XDG_CACHE_HOME/hf"
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$HOME" "$DGLDEFAULTDIR" "$TORCH_HOME" "$SLICES_MODEL_CACHE"
