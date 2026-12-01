#!/usr/bin/env bash
set -Eeuo pipefail
P71="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(realpath "$P71/../..")"
export P71 ROOT
export PATH="$ROOT/environment/.venv/bin:$PATH"
paths=("$P71/src" "$ROOT/repositories/SLICES-v4.0.2/src" "$ROOT/p15_20261122/src")
paths+=("$ROOT/experiments/P62_serialization_marginal_likelihood/src" "$ROOT/experiments/P63_eml_multiseed_mechanism_attribution/src")
for x in P65_evaluation_reliability_audit P64_distribution_preserving_finetuning P63_eml_multiseed_mechanism_attribution P62_serialization_marginal_likelihood P45_advanced_sequence_architecture P44_grammar_aware_event_denoising P38_token_level_diversity_attribution P30_constrained_curriculum P28_fudge_mbr P27_pretrain_transfer P26_dataset_reconstruction P24_nlp_training_algorithms P20_multiview_contrastive_cpu P18_graph_attention_cpu P17_cross_attention P16_constraint_validation P46_mtp_k2_replication P60_structure_aware_discrete_diffusion; do paths+=("$ROOT/experiments/$x/src"); done
paths+=("$ROOT/experiments/P62_serialization_marginal_likelihood/src" "$ROOT/experiments/P63_eml_multiseed_mechanism_attribution/src")
paths+=("$ROOT/experiments/P43_structured_sequence_research/scripts" "$ROOT/scripts")
export PYTHONPATH="$(IFS=:; echo "${paths[*]}")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 SLICES_DEVICE=cpu
export XDG_CACHE_HOME="$P71/.runtime/cache" TMPDIR="$P71/.runtime/tmp" MPLCONFIGDIR="$P71/.runtime/mpl"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" SLICES_MODEL_CACHE="$P71/.runtime/models"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$SLICES_MODEL_CACHE"
cd "$P71"

export CUDA_VISIBLE_DEVICES=
