#!/usr/bin/env bash
set -euo pipefail
cd @EARLY_EXPERIMENTS_ROOT@/20261121_compute-1_pgcd_p1
export ROOT="$PWD"
export BANK=@DIAGNOSTIC_ROOT@
export UPSTREAM="$BANK/upstream"
export PYTHONPATH="$UPSTREAM/src:$BANK/runtime/deps:$BANK/p15_20261120/src/experimental:$ROOT/pgcd/src"
export CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu SLICES_CPU_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TMPDIR="$ROOT/runtime/tmp" XDG_CACHE_HOME="$ROOT/runtime/cache" MPLCONFIGDIR="$ROOT/runtime/mpl"
export PY=@WORKSPACE@/alm/.venv/bin/python
sha256sum --check --quiet audit/p0_replay_source.sha256
set -o noclobber
{
  date -Is
  hostname
  "$PY" --version
  GIT_OPTIONAL_LOCKS=0 git -C "$UPSTREAM" rev-parse HEAD
  GIT_OPTIONAL_LOCKS=0 git -C "$UPSTREAM" status --porcelain=v1
  sha256sum "$UPSTREAM"/MatterGPT/{0_dataset/train_data.csv,0_dataset/val_data.csv,1_train_generate/model/eform_bandgap.ini,1_train_generate/model/eform_bandgap_vocab.json}
} >audit/cpu_environment.txt
"$PY" -u pgcd/src/test_sampling.py >pgcd/logs/cpu_sampling_tests.log 2>&1
/usr/bin/time -v "$PY" -u pgcd/src/replay_prefix.py >pgcd/logs/prefix_gate.log 2>&1
