#!/usr/bin/env bash
P96_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
P96_EXP=$(dirname "$P96_DIR")
P96_PROJECT=$(dirname "$P96_EXP")
export CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 SLICES_DEVICE=cpu
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$P96_DIR/runtime" XDG_CACHE_HOME="$P96_DIR/runtime/cache" MPLCONFIGDIR="$P96_DIR/runtime/cache/mpl"
export SLICES_MODEL_CACHE="$P96_DIR/runtime/cache/nequip"
export PYTHONPATH="$P96_DIR/src:$P96_PROJECT/repositories/SLICES-v4.0.2/src:$P96_EXP/P95_reconstruction_property_bottleneck_attribution/src:$P96_EXP/P75_component_aware_reconstruction/src:$P96_EXP/P74_disconnected_graph_reconstruction_audit/src:$P96_EXP/P53_periodic_graph_relation_prediction/src:$P96_EXP/P73_c2_failure_mechanism_audit/src"
export PY96="$P96_PROJECT/environment/.venv/bin/python"
mkdir -p "$SLICES_MODEL_CACHE" "$MPLCONFIGDIR"
