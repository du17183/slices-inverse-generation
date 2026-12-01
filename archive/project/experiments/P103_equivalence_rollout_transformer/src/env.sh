#!/usr/bin/env bash
p103=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
project103=$(dirname "$(dirname "$p103")")
export PY103="$project103/environment/.venv/bin/python"
export PYTHONPATH="$p103/src:$project103/repositories/SLICES-v4.0.2/src:$project103/experiments/P53_periodic_graph_relation_prediction/src:$project103/experiments/P102_periodic_graph_identifiability_transformer/src:$project103/p15_20261122/src:$project103/experiments/P30_constrained_curriculum/src:$project103/../experiments/20261121_compute-1_mattergpt_p10/src"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$p103/logs/mpl_cache"
mkdir -p "$MPLCONFIGDIR"
