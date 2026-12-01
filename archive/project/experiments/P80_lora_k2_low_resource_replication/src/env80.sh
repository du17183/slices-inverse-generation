#!/usr/bin/env bash
P80_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P80_P77="$P80_HOME/../P77_finetuning_capability_retention"
P80_X="$P80_HOME/../P76X_bsp_exploratory_pilot"
source <(sed '/^mkdir -p/d' "$P80_X/src/runtime.sh" | sed "s|^export X76=.*|export X76='$P80_X'|")
export P80_HOME P80_P77
export PYTHONPATH="$P80_HOME/src:$P80_HOME/../P79_lora_low_resource_conditional_generation/src:$P80_P77/src:$PYTHONPATH"
export TMPDIR="$P80_HOME/runtime/tmp" XDG_CACHE_HOME="$P80_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
