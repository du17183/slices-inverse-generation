#!/usr/bin/env bash
export NEW_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export EXP="$(dirname "$NEW_HOME")"
export P88_SRC="$EXP/P88_adamtp_structure_aware_mechanism/src"
export P86_HOME="$EXP/P86_large_scale_transformer_innovation_search"
source <(sed '/^mkdir -p/d; s|^export P86_HOME=.*|export P86_HOME="$EXP/P86_large_scale_transformer_innovation_search"|' "$P86_HOME/src/env86.sh")
export PYTHONPATH="$NEW_HOME/src:$EXP/P92_structured_transformer_architecture/src:$P88_SRC:$EXP/P87_positive_transformer_candidate_replication/src:$PYTHONPATH"
export TMPDIR="$NEW_HOME/runtime/tmp" XDG_CACHE_HOME="$NEW_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
