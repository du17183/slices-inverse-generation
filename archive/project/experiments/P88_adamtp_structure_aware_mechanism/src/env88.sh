#!/usr/bin/env bash
export P88_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export P88_PREV="$(dirname "$P88_HOME")/P87_positive_transformer_candidate_replication"
export P86_HOME="$(dirname "$P88_HOME")/P86_large_scale_transformer_innovation_search"
source <(sed '/^mkdir -p/d; s|^export P86_HOME=.*|export P86_HOME="$(dirname "$P88_HOME")/P86_large_scale_transformer_innovation_search"|' "$P86_HOME/src/env86.sh")
export PYTHONPATH="$P88_HOME/src:$P88_PREV/src:$PYTHONPATH"
export TMPDIR="$P88_HOME/runtime/tmp" XDG_CACHE_HOME="$P88_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
