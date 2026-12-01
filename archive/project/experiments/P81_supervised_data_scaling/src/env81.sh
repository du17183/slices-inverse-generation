#!/usr/bin/env bash
P81_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P81_P77="$P81_HOME/../P77_finetuning_capability_retention"
P81_X="$P81_HOME/../P76X_bsp_exploratory_pilot"
source <(sed '/^mkdir -p/d' "$P81_X/src/runtime.sh" | sed "s|^export X76=.*|export X76='$P81_X'|")
export P81_HOME P81_P77
export PYTHONPATH="$P81_HOME/src:$P81_HOME/../P79_lora_low_resource_conditional_generation/src:$P81_P77/src:$P81_HOME/../P26_dataset_reconstruction/src:$PYTHONPATH"
export TMPDIR="$P81_HOME/runtime/tmp" XDG_CACHE_HOME="$P81_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
