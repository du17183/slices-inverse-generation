#!/bin/bash
P52="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(cd "$P52/../.." && pwd -P)"
P47="$ROOT/experiments/P47_constraint_aware_mtp"
P50="$ROOT/experiments/P50_mtp_future_supervision_research"
export P52 P50 ROOT P47 P52_PY="$ROOT/environment/.venv/bin/python"
export PYTHONPATH="$ROOT/repositories/SLICES-v4.0.2/src:$P52/src:$P50/src:$ROOT/experiments/P49_sequential_mtp/src:$P47/src:$ROOT/experiments/P46_mtp_k2_replication/src:$ROOT/experiments/P45_advanced_sequence_architecture/src:$ROOT/experiments/P44_grammar_aware_event_denoising/src:$ROOT/experiments/P43_structured_sequence_research/scripts:$ROOT/experiments/P38_token_level_diversity_attribution/src:$ROOT/experiments/P18_graph_attention_cpu/src:$ROOT/experiments/P30_constrained_curriculum/src:$ROOT/experiments/P28_fudge_mbr/src:$ROOT/experiments/P27_pretrain_transfer/src:$ROOT/experiments/P26_dataset_reconstruction/src:$ROOT/experiments/P24_nlp_training_algorithms/src:$ROOT/experiments/P17_cross_attention/src:$ROOT/p15_20261122/src:$ROOT/experiments/P16_constraint_validation/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 SLICES_DEVICE=cpu
export TMPDIR="$P52/runtime/tmp" XDG_CACHE_HOME="$P52/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/compiled_models"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR" "$SLICES_MODEL_CACHE"
