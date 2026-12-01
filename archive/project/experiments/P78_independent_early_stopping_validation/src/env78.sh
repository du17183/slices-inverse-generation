#!/usr/bin/env bash
P78_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P78_P77="$P78_HOME/../P77_finetuning_capability_retention"
P78_X="$P78_HOME/../P76X_bsp_exploratory_pilot"
source <(sed '/^mkdir -p/d' "$P78_X/src/runtime.sh" | sed "s|^export X76=.*|export X76='$P78_X'|")
export P78_HOME P78_P77
export PYTHONPATH="$P78_HOME/src:$P78_P77/src:$PYTHONPATH"
export TMPDIR="$P78_HOME/runtime/tmp" XDG_CACHE_HOME="$P78_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
