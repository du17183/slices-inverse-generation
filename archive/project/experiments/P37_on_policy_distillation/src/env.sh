#!/bin/bash
P37="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(cd "$P37/../.." && pwd -P)"
P37_PY="$ROOT/environment/.venv/bin/python"
export PYTHONPATH="$P37/../P33_exact_speculative_decoding/src:$P37/../P32_mrt_graph_dbs/src:$P37/src:$P37/../P36_constrained_decoding_distillation/src:$P37/../P35_factorized_structured_head/src:$P37/../P34_mapelites_grpo/src:$ROOT/experiments/P31_dpp_dpo/src:$ROOT/experiments/P18_graph_attention_cpu/src:$ROOT/experiments/P30_constrained_curriculum/src:$ROOT/experiments/P29_serialization_cfg/src:$ROOT/experiments/P28_fudge_mbr/src:$ROOT/experiments/P27_pretrain_transfer/src:$ROOT/experiments/P26_dataset_reconstruction/src:$ROOT/experiments/P24_nlp_training_algorithms/src:$ROOT/experiments/P17_cross_attention/src:$ROOT/p15_20261122/src:$ROOT/experiments/P16_constraint_validation/src:$ROOT/repositories/SLICES-v4.0.2/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$ROOT/runtime/cache/slices_nequip"
export TMPDIR="$P37/runtime/tmp" XDG_CACHE_HOME="$P37/runtime/cache" CUDA_CACHE_PATH="$P37/runtime/cache/cuda"
export MPLCONFIGDIR="$P37/runtime/cache/mpl" NEQUIP_CACHE_DIR="$P37/runtime/cache/nequip"
export DGLDEFAULTDIR="$P37/runtime/cache/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$NEQUIP_CACHE_DIR" "$DGLDEFAULTDIR"
