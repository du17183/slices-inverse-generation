#!/usr/bin/env bash
P57B="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P57="$(cd "$P57B/.." && pwd -P)"
ROOT="$(cd "$P57/../.." && pwd -P)"
EX="$ROOT/experiments"
export P57B P57 ROOT P57B_PY="$ROOT/environment/.venv/bin/python"
export PYTHONPATH="$P57B/src:$P57/src:$EX/P56_innovation_discovery/src:$ROOT/repositories/SLICES-v4.0.2/src:$EX/P46_mtp_k2_replication/src:$EX/P45_advanced_sequence_architecture/src:$EX/P44_grammar_aware_event_denoising/src:$EX/P43_structured_sequence_research/scripts:$EX/P38_token_level_diversity_attribution/src:$EX/P18_graph_attention_cpu/src:$EX/P30_constrained_curriculum/src:$EX/P28_fudge_mbr/src:$EX/P27_pretrain_transfer/src:$EX/P26_dataset_reconstruction/src:$EX/P24_nlp_training_algorithms/src:$EX/P17_cross_attention/src:$ROOT/p15_20261122/src:$EX/P16_constraint_validation/src"
export HOME="$P57B/runtime/home" TMPDIR="$P57B/runtime/tmp" XDG_CACHE_HOME="$P57B/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" SLICES_MODEL_CACHE="$XDG_CACHE_HOME/compiled_models"
export SLICES_DEVICE=cpu DGLBACKEND=pytorch MPLBACKEND=Agg HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$HOME" "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$MPLCONFIGDIR" "$DGLDEFAULTDIR" "$SLICES_MODEL_CACHE"
