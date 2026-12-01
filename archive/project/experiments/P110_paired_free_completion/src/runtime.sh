#!/usr/bin/env bash
p110=$(cd "$(dirname "$P110_RUNTIME")/.." && pwd -P)
p109="$(dirname "$p110")/P109_frozen_same_state_prediction"
source <(sed '/^mkdir -p/d; s|^p109=.*|p109="$(dirname "$p110")/P109_frozen_same_state_prediction"|' "$p109/src/runtime.sh")
export PY110="$PY109" PYTHONPATH="$p110/src:$PYTHONPATH"
export TMPDIR="$p110/logs/tmp" XDG_CACHE_HOME="$p110/logs/cache" HOME="$p110/logs/home"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" HF_HOME="$XDG_CACHE_HOME/hf"
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export ALIGNN_PY="@WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$HOME" "$DGLDEFAULTDIR" "$TORCH_HOME" "$SLICES_MODEL_CACHE"
