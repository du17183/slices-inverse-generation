#!/usr/bin/env bash
p107=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
export P107_HOME="$p107"
proj=$(dirname "$(dirname "$p107")")
exp="$proj/experiments"
p104="$exp/P104_equivalence_aware_transformer_pilot"
export P104_P97="$exp/P97_multitarget_pra_k2_validation"
source <(sed '/^mkdir -p/d; s|^P97_HERE=.*|P97_HERE="$P104_P97"|' "$P104_P97/src/env.sh")
export PY107="$proj/environment/.venv/bin/python"
export PYTHONPATH="$p107/src:$p104/src:$exp/P101_niam_free_generation_validation/src:$exp/P103_equivalence_rollout_transformer/src:$proj/../experiments/20261121_compute-1_mattergpt_p10/src:$PYTHONPATH:$proj/repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$p107/logs/tmp" XDG_CACHE_HOME="$p107/logs/cache" HOME="$p107/logs/home"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip"
export TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" HF_HOME="$XDG_CACHE_HOME/hf"
mkdir -p "$TMPDIR" "$HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR" "$SLICES_MODEL_CACHE" "$TRITON_CACHE_DIR" "$HF_HOME"

