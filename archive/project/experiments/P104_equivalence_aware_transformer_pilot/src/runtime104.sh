#!/usr/bin/env bash
p104=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
p104_parent=$(dirname "$p104")
p104_project=$(dirname "$p104_parent")
P104_P97="$p104_parent/P97_multitarget_pra_k2_validation"
source <(sed '/^mkdir -p/d; s|^P97_HERE=.*|P97_HERE="'"$P104_P97"'"|' "$P104_P97/src/env.sh")
export PY104="$p104_project/environment/.venv/bin/python"
export PYTHONPATH="$p104/src:$p104_parent/P101_niam_free_generation_validation/src:$p104_parent/P103_equivalence_rollout_transformer/src:$p104_project/../experiments/20261121_compute-1_mattergpt_p10/src:$PYTHONPATH:$p104_project/repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$p104/logs/tmp" XDG_CACHE_HOME="$p104/logs/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR" "$SLICES_MODEL_CACHE"
