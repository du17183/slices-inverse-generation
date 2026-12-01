#!/bin/bash
export SLICES_ROOT=@PROJECT_ROOT@
export P42_DIR="$SLICES_ROOT/experiments/P42_composition_residual_identifiability"
export P42_PY="$SLICES_ROOT/environment/.venv/bin/python"
export PYTHONPATH="$P42_DIR/src:$SLICES_ROOT/experiments/P40_condition_hierarchical_generation/src:$SLICES_ROOT/experiments/P39_eos_boundary_branching/src:$SLICES_ROOT/experiments/P38_token_level_diversity_attribution/src:$SLICES_ROOT/experiments/P33_exact_speculative_decoding/src:$SLICES_ROOT/experiments/P18_graph_attention_cpu/src:$SLICES_ROOT/experiments/P30_constrained_curriculum/src:$SLICES_ROOT/experiments/P29_serialization_cfg/src:$SLICES_ROOT/experiments/P28_fudge_mbr/src:$SLICES_ROOT/experiments/P27_pretrain_transfer/src:$SLICES_ROOT/experiments/P26_dataset_reconstruction/src:$SLICES_ROOT/experiments/P24_nlp_training_algorithms/src:$SLICES_ROOT/experiments/P17_cross_attention/src:$SLICES_ROOT/p15_20261122/src:$SLICES_ROOT/experiments/P16_constraint_validation/src:$SLICES_ROOT/repositories/SLICES-v4.0.2/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu HF_HUB_OFFLINE=1
export TMPDIR="$P42_DIR/runtime/tmp" XDG_CACHE_HOME="$P42_DIR/runtime/cache" MPLCONFIGDIR="$P42_DIR/runtime/cache/mpl" DGLDEFAULTDIR="$P42_DIR/runtime/cache/dgl"
export DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$MPLCONFIGDIR" "$DGLDEFAULTDIR"
