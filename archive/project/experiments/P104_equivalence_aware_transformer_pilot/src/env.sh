#!/usr/bin/env bash
p104=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
p104_project=$(dirname "$(dirname "$p104")")
p104_exp=$p104_project/experiments
export PY104="$p104_project/environment/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$p104/logs/cache" MPLCONFIGDIR="$p104/logs/mpl" TMPDIR="$p104/logs/tmp"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"
export PYTHONPATH="$p104/src:$p104_exp/P103_equivalence_rollout_transformer/src:$p104_project/repositories/SLICES-v4.0.2/src:$p104_exp/P53_periodic_graph_relation_prediction/src:$p104_exp/P102_periodic_graph_identifiability_transformer/src:$p104_project/p15_20261122/src:$p104_exp/P30_constrained_curriculum/src:$p104_project/../experiments/20261121_compute-1_mattergpt_p10/src"
export DGLDEFAULTDIR="$p104/logs/cache/dgl" TORCH_HOME="$p104/logs/cache/torch"
