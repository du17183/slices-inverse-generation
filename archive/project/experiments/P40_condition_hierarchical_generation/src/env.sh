#!/bin/bash
export P40_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export SLICES_ROOT="$(cd "$P40_DIR/../.." && pwd -P)"
export P40_PY="$SLICES_ROOT/environment/.venv/bin/python"
export PYTHONPATH="$P40_DIR/src:$SLICES_ROOT/experiments/P39_eos_boundary_branching/src:$SLICES_ROOT/experiments/P38_token_level_diversity_attribution/src:$SLICES_ROOT/experiments/P33_exact_speculative_decoding/src:$SLICES_ROOT/experiments/P18_graph_attention_cpu/src:$SLICES_ROOT/experiments/P30_constrained_curriculum/src:$SLICES_ROOT/experiments/P29_serialization_cfg/src:$SLICES_ROOT/experiments/P28_fudge_mbr/src:$SLICES_ROOT/experiments/P27_pretrain_transfer/src:$SLICES_ROOT/experiments/P26_dataset_reconstruction/src:$SLICES_ROOT/experiments/P24_nlp_training_algorithms/src:$SLICES_ROOT/experiments/P17_cross_attention/src:$SLICES_ROOT/p15_20261122/src:$SLICES_ROOT/experiments/P16_constraint_validation/src:$SLICES_ROOT/repositories/SLICES-v4.0.2/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$SLICES_ROOT/runtime/cache/slices_nequip"
export TMPDIR="$P40_DIR/runtime/tmp" XDG_CACHE_HOME="$P40_DIR/runtime/cache" CUDA_CACHE_PATH="$P40_DIR/runtime/cache/cuda"
export MPLCONFIGDIR="$P40_DIR/runtime/cache/mpl" NEQUIP_CACHE_DIR="$P40_DIR/runtime/cache/nequip"
export DGLDEFAULTDIR="$P40_DIR/runtime/cache/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$NEQUIP_CACHE_DIR" "$DGLDEFAULTDIR"
