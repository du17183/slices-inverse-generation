#!/usr/bin/env bash
p94=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
exp=$(dirname "$p94")
project=$(dirname "$exp")
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 SLICES_DEVICE=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$p94/runtime/cache" TMPDIR="$p94/runtime" MPLCONFIGDIR="$p94/runtime/cache/mpl"
export PYTHONPATH="$p94/src:$exp/P65_evaluation_reliability_audit/src:$exp/P43_structured_sequence_research/scripts:$exp/P38_token_level_diversity_attribution/src:$exp/P27_pretrain_transfer/src:$exp/P18_graph_attention_cpu/src:$exp/P30_constrained_curriculum/src:$project/repositories/SLICES-v4.0.2/src:$project/p15_20261122/src"
export P94_PY="$project/environment/.venv/bin/python"
