#!/bin/bash
P56="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(cd "$P56/../.." && pwd -P)"
export P56 ROOT P56_PY="$ROOT/environment/.venv/bin/python"
export PYTHONPATH="$ROOT/repositories/SLICES-v4.0.2/src:$P56/src:$ROOT/experiments/P53_periodic_graph_relation_prediction/src:$ROOT/experiments/P46_mtp_k2_replication/src:$ROOT/experiments/P45_advanced_sequence_architecture/src:$ROOT/experiments/P44_grammar_aware_event_denoising/src:$ROOT/experiments/P43_structured_sequence_research/scripts:$ROOT/experiments/P38_token_level_diversity_attribution/src:$ROOT/experiments/P18_graph_attention_cpu/src:$ROOT/experiments/P30_constrained_curriculum/src:$ROOT/experiments/P28_fudge_mbr/src:$ROOT/experiments/P27_pretrain_transfer/src:$ROOT/experiments/P26_dataset_reconstruction/src:$ROOT/experiments/P24_nlp_training_algorithms/src:$ROOT/experiments/P17_cross_attention/src:$ROOT/p15_20261122/src:$ROOT/experiments/P16_constraint_validation/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$ROOT/runtime/cache/slices_nequip"
export HOME="$P56/runtime/home" TMPDIR="$P56/runtime/tmp" XDG_CACHE_HOME="$P56/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$HOME" "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
export SLICES_MODEL_CACHE="$P56/runtime/cache/compiled_models"
mkdir -p "$SLICES_MODEL_CACHE"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 QT_QPA_PLATFORM=offscreen
