#!/usr/bin/env bash
P57="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(cd "$P57/../.." && pwd -P)"
EXP="$ROOT/experiments"
export P57 ROOT P57_PY="$ROOT/environment/.venv/bin/python"
export PYTHONPATH="$P57/src:$P57/tests:$EXP/P56_innovation_discovery/src:$ROOT/repositories/SLICES-v4.0.2/src:$EXP/P46_mtp_k2_replication/src:$EXP/P45_advanced_sequence_architecture/src:$EXP/P44_grammar_aware_event_denoising/src:$EXP/P43_structured_sequence_research/scripts:$EXP/P38_token_level_diversity_attribution/src:$EXP/P18_graph_attention_cpu/src:$EXP/P30_constrained_curriculum/src:$EXP/P28_fudge_mbr/src:$EXP/P27_pretrain_transfer/src:$EXP/P26_dataset_reconstruction/src:$EXP/P24_nlp_training_algorithms/src:$EXP/P17_cross_attention/src:$ROOT/p15_20261122/src:$EXP/P16_constraint_validation/src"
export HOME="$P57/runtime/home" TMPDIR="$P57/runtime/tmp" XDG_CACHE_HOME="$P57/runtime/cache"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCH_HOME="$XDG_CACHE_HOME/torch"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" SLICES_MODEL_CACHE="$XDG_CACHE_HOME/compiled_models"
export SLICES_DEVICE=cpu DGLBACKEND=pytorch MPLBACKEND=Agg HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$HOME" "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$MPLCONFIGDIR" "$DGLDEFAULTDIR" "$SLICES_MODEL_CACHE"
