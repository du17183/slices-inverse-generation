#!/usr/bin/env bash
P97_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
P97_EXP=$(dirname "$P97_HERE")
P97_PROJ=$(dirname "$P97_EXP")
P97_P93="$P97_EXP/P93_pra_k2_synergy_validation"
source <(sed '/^mkdir -p/d' "$P97_P93/src/env.sh" | sed "s|^export NEW_HOME=.*|export NEW_HOME='$P97_P93'|")
export PY97="$P97_PROJ/environment/.venv/bin/python"
export PYTHONPATH="$P97_HERE/src:$PYTHONPATH:$P97_EXP/P96_component_aware_backend_repair/src:$P97_EXP/P95_reconstruction_property_bottleneck_attribution/src:$P97_EXP/P75_component_aware_reconstruction/src:$P97_EXP/P74_disconnected_graph_reconstruction_audit/src:$P97_EXP/P53_periodic_graph_relation_prediction/src:$P97_EXP/P73_c2_failure_mechanism_audit/src"
export CUDA_VISIBLE_DEVICES= TMPDIR="$P97_HERE/runtime/tmp" XDG_CACHE_HOME="$P97_HERE/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
export SLICES_MODEL_CACHE="$P97_HERE/runtime/cache/slices_nequip"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR" "$SLICES_MODEL_CACHE"
