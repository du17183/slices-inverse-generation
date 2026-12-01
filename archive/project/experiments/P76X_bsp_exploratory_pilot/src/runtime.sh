#!/usr/bin/env bash
export X76="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export X76_ROOT="$(cd "$X76/../.." && pwd -P)"
export X76_PY="$X76_ROOT/environment/.venv/bin/python"
X76_E="$X76_ROOT/experiments"
export PYTHONPATH="$X76/src:$X76_ROOT/repositories/SLICES-v4.0.2/src:$X76_E/P76_bidirectional_structure_property_mattergpt/src:$X76_E/P46_mtp_k2_replication/src:$X76_E/P45_advanced_sequence_architecture/src:$X76_E/P44_grammar_aware_event_denoising/src:$X76_E/P43_structured_sequence_research/scripts:$X76_E/P38_token_level_diversity_attribution/src:$X76_E/P18_graph_attention_cpu/src:$X76_E/P30_constrained_curriculum/src:$X76_E/P28_fudge_mbr/src:$X76_E/P27_pretrain_transfer/src:$X76_E/P26_dataset_reconstruction/src:$X76_E/P24_nlp_training_algorithms/src:$X76_E/P17_cross_attention/src:$X76_ROOT/p15_20261122/src:$X76_E/P16_constraint_validation/src:$X76_E/P65_evaluation_reliability_audit/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 SLICES_DEVICE=cpu
export TMPDIR="$X76/runtime/tmp" XDG_CACHE_HOME="$X76/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" DGLBACKEND=pytorch MPLBACKEND=Agg
export SLICES_MODEL_CACHE="$X76_ROOT/runtime/cache/slices_nequip"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
export PYTHONPATH="$PYTHONPATH:$X76_E/P62_serialization_marginal_likelihood/src:$X76_E/P63_eml_multiseed_mechanism_attribution/src"
