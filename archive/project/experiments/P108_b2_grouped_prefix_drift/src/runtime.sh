#!/usr/bin/env bash
p108=$(cd "$(dirname "$P108_RUNTIME")/.." && pwd -P)
pbase=$(dirname "$p108")
p107="$pbase/P107_c2_aware_active_row_scheduling"
source <(sed '/^mkdir -p/d; s|^p107=.*|p107="$pbase/P107_c2_aware_active_row_scheduling"|' "$p107/src/runtime.sh")
export PY108="$PY107"
export PYTHONPATH="$p108:$p108/src:$pbase/P38_token_level_diversity_attribution/src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$p108/logs/tmp" XDG_CACHE_HOME="$p108/logs/cache" HOME="$p108/logs/home"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" HF_HOME="$XDG_CACHE_HOME/hf"
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$HOME" "$DGLDEFAULTDIR" "$TORCH_HOME"

