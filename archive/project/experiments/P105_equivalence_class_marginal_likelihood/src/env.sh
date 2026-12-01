#!/usr/bin/env bash
p105=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
base105=$(dirname "$(dirname "$p105")")
exp105=$base105/experiments
export PY105="$base105/environment/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$p105/logs/cache" MPLCONFIGDIR="$p105/logs/mpl" TMPDIR="$p105/logs/tmp"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"
export PYTHONPATH="$p105/src:$exp105/P104_equivalence_aware_transformer_pilot/src:$exp105/P103_equivalence_rollout_transformer/src:$base105/repositories/SLICES-v4.0.2/src:$exp105/P53_periodic_graph_relation_prediction/src:$exp105/P102_periodic_graph_identifiability_transformer/src:$base105/p15_20261122/src:$exp105/P30_constrained_curriculum/src:$base105/../experiments/20261121_compute-1_mattergpt_p10/src"
