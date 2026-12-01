#!/usr/bin/env bash
p114="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
p113="$(dirname "$p114")/P113_pra_k2_d4_triple_combination"
source <(sed '/^mkdir -p/d; s|^p113=.*|p113="$(dirname "$p114")/P113_pra_k2_d4_triple_combination"|' "$p113/src/runtime.sh")
export PY114="$PY113" PYTHONPATH="$p114/src:$p113/src:$PYTHONPATH" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$p114/logs/tmp" XDG_CACHE_HOME="$p114/logs/cache" PYTHONPYCACHEPREFIX="$p114/logs/cache/pyc"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" HF_HOME="$XDG_CACHE_HOME/hf"
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
