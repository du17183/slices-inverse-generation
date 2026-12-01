#!/usr/bin/env bash
set -e
p112="$(cd "$(dirname "$P112_RUNTIME")/.." && pwd -P)"
p111="$(dirname "$p112")/P111_diversity_preserving_generation"
source <(sed '/^mkdir -p/d; s|^p111=.*|p111="$(dirname "$p112")/P111_diversity_preserving_generation"|' "$p111/src/runtime.sh")
p_exp="$(dirname "$p112")"
p93="$p_exp/P93_pra_k2_synergy_validation"
p97="$p_exp/P97_multitarget_pra_k2_validation"
p104="$p_exp/P104_equivalence_aware_transformer_pilot"
export PY112="$PY111" PYTHONPATH="$p112/src:$p97/src:$p93/src:$p_exp/P92_structured_transformer_architecture/src:$p_exp/P86_large_scale_transformer_innovation_search/src:$p104/src:$p_exp/P53_periodic_graph_relation_prediction/src:$p_exp/P103_equivalence_rollout_transformer/src:$p_exp/P101_niam_free_generation_validation/src:$p_exp/P88_adamtp_structure_aware_mechanism/src:$p_exp/P87_positive_transformer_candidate_replication/src:$p_exp/P79_lora_low_resource_conditional_generation/src:$p_exp/P82_large_scale_conditional_control_replication/src:$p_exp/../../experiments/20261121_compute-1_mattergpt_p10/src:$PYTHONPATH"
export TMPDIR="$p112/logs/tmp" XDG_CACHE_HOME="$p112/logs/cache" HOME="$p112/logs/home" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" HF_HOME="$XDG_CACHE_HOME/hf"
export SLICES_MODEL_CACHE="$XDG_CACHE_HOME/slices_nequip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$HOME" "$DGLDEFAULTDIR" "$TORCH_HOME" "$SLICES_MODEL_CACHE"
