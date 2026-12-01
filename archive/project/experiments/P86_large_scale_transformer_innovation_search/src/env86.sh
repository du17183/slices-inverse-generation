#!/usr/bin/env bash
export P86_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P86_E="$(dirname "$P86_HOME")"
export P82_HOME="$P86_E/P82_large_scale_conditional_control_replication"
export P82_P81="$P86_E/P81_supervised_data_scaling"
P86_X="$P86_E/P76X_bsp_exploratory_pilot"
source <(sed '/^mkdir -p/d' "$P86_X/src/runtime.sh" | sed "s|^export X76=.*|export X76='$P86_X'|")
export PYTHONPATH="$P86_HOME/src:$P86_E/P85_transformer_architecture_benchmark/src:$P82_HOME/src:$P82_P81/src:$P86_E/P79_lora_low_resource_conditional_generation/src:$P86_E/P77_finetuning_capability_retention/src:$P86_E/P26_dataset_reconstruction/src:$PYTHONPATH"
export TMPDIR="$P86_HOME/runtime/tmp" XDG_CACHE_HOME="$P86_HOME/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
export ALIGNN_PY=@WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python
export CUDA_VISIBLE_DEVICES=
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
