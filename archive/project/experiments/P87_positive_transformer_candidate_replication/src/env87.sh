#!/usr/bin/env bash
export P87_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export P87_OLD="$(dirname "$P87_HOME")/P86_large_scale_transformer_innovation_search"
source <(sed '/^mkdir -p/d; s|^export P86_HOME=.*|export P86_HOME="$P87_OLD"|' "$P87_OLD/src/env86.sh")
export PYTHONPATH="$P87_HOME/src:$PYTHONPATH"
export TMPDIR="$P87_HOME/runtime/tmp" XDG_CACHE_HOME="$P87_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
export CUDA_VISIBLE_DEVICES=
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
