#!/usr/bin/env bash
p106=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
b106=$(dirname "$(dirname "$p106")")
e106=$b106/experiments
export PY106="$b106/environment/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$p106/logs/cache" MPLCONFIGDIR="$p106/logs/mpl" TMPDIR="$p106/logs/tmp"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"
export PYTHONPATH="$p106/src:$e106/P104_equivalence_aware_transformer_pilot/src:$e106/P103_equivalence_rollout_transformer/src:$b106/repositories/SLICES-v4.0.2/src:$e106/P53_periodic_graph_relation_prediction/src:$e106/P102_periodic_graph_identifiability_transformer/src:$b106/p15_20261122/src:$e106/P30_constrained_curriculum/src:$b106/../experiments/20261121_compute-1_mattergpt_p10/src"
