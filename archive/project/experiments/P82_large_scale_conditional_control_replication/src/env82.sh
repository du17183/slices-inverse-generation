#!/usr/bin/env bash
P82_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P82_E="$(dirname "$P82_HOME")"
P82_P81="$P82_E/P81_supervised_data_scaling"
P82_X="$P82_E/P76X_bsp_exploratory_pilot"
source <(sed '/^mkdir -p/d' "$P82_X/src/runtime.sh" | sed "s|^export X76=.*|export X76='$P82_X'|")
export P82_HOME P82_P81
export PYTHONPATH="$P82_HOME/src:$P82_P81/src:$P82_E/P79_lora_low_resource_conditional_generation/src:$P82_E/P77_finetuning_capability_retention/src:$P82_E/P26_dataset_reconstruction/src:$PYTHONPATH"
export TMPDIR="$P82_HOME/runtime/tmp" XDG_CACHE_HOME="$P82_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
