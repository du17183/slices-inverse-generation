#!/usr/bin/env bash
export P91_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export P91_PREV="$(dirname "$P91_HOME")/P88_adamtp_structure_aware_mechanism"
export P90_HOME="$(dirname "$P91_HOME")/P90_beyond_mtp_transformer_component_search"
export P86_HOME="$(dirname "$P91_HOME")/P86_large_scale_transformer_innovation_search"
source <(sed '/^mkdir -p/d; s|^export P86_HOME=.*|export P86_HOME="$(dirname "$P91_HOME")/P86_large_scale_transformer_innovation_search"|' "$P86_HOME/src/env86.sh")
export PYTHONPATH="$P91_HOME/src:$P90_HOME/src:$PYTHONPATH"
export TMPDIR="$P91_HOME/runtime/tmp" XDG_CACHE_HOME="$P91_HOME/runtime/cache" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" CUDA_VISIBLE_DEVICES=
export NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
