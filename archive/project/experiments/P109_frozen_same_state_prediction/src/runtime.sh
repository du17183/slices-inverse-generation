#!/usr/bin/env bash
p109=$(cd "$(dirname "$P109_RUNTIME")/.." && pwd -P)
p108="$(dirname "$p109")/P108_b2_grouped_prefix_drift"
source <(sed '/^mkdir -p/d; s|^p108=.*|p108="$(dirname "$p109")/P108_b2_grouped_prefix_drift"|' "$p108/src/runtime.sh")
export PY109="$PY108" PYTHONPATH="$p109/src:$PYTHONPATH"
export TMPDIR="$p109/logs/tmp" XDG_CACHE_HOME="$p109/logs/cache" HOME="$p109/logs/home"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" HF_HOME="$XDG_CACHE_HOME/hf"
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$HOME" "$DGLDEFAULTDIR" "$TORCH_HOME"
