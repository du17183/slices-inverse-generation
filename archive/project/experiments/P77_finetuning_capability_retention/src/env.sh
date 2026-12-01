#!/usr/bin/env bash
P77_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P77_OLD="$P77_HOME/../P76X_bsp_exploratory_pilot"
# Read dependency path declarations while leaving all caches in this experiment.
source <(sed '/^mkdir -p/d' "$P77_OLD/src/runtime.sh" | sed "s|^export X76=.*|export X76='$P77_OLD'|")
export P77_HOME P77_OLD
export PYTHONPATH="$P77_HOME/src:$PYTHONPATH"
export TMPDIR="$P77_HOME/runtime/tmp" XDG_CACHE_HOME="$P77_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
