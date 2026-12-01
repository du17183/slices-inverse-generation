#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P61="$PWD"
ROOT="$(realpath ../..)"
export P61 ROOT
export PATH="$ROOT/environment/.venv/bin:$PATH"
paths=("$P61/src" "$P61/../P60_structure_aware_discrete_diffusion/src" "$ROOT/repositories/SLICES-v4.0.2/src" "$ROOT/p15_20261122/src")
for folder in P16_constraint_validation P17_cross_attention P18_graph_attention_cpu P24_nlp_training_algorithms P26_dataset_reconstruction P27_pretrain_transfer P28_fudge_mbr P30_constrained_curriculum P38_token_level_diversity_attribution P44_grammar_aware_event_denoising P45_advanced_sequence_architecture P46_mtp_k2_replication; do paths+=("$ROOT/experiments/$folder/src"); done
paths+=("$ROOT/experiments/P43_structured_sequence_research/scripts")
export PYTHONPATH="$(IFS=:; echo "${paths[*]}")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HOME="$P61/.runtime/home" XDG_CACHE_HOME="$P61/.runtime/cache" TMPDIR="$P61/.runtime/tmp"
export SLICES_DEVICE=cpu SLICES_MODEL_CACHE="$P61/.runtime/models"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$HOME" "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$SLICES_MODEL_CACHE"
