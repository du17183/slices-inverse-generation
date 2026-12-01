#!/usr/bin/env bash
P101="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P97="$(dirname "$P101")/P97_multitarget_pra_k2_validation"
source <(sed '/^mkdir -p/d; s|^P97_HERE=.*|P97_HERE="'"$P97"'"|' "$P97/src/env.sh")
export P101 PY101="$PY97" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH="$P101/src:$(dirname "$P101")/P100_node_identity_reference_query/src:$PYTHONPATH:$(dirname "$(dirname "$P101")")/repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
export HOME="$P101/runtime/home" TMPDIR="$P101/runtime/tmp" XDG_CACHE_HOME="$P101/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR" "$SLICES_MODEL_CACHE"
