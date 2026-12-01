#!/usr/bin/env bash
set -eu
source src/environment.sh
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES='' DGLBACKEND=pytorch
env_python="$P14_DXL/matinvent_cpu_environments_20261116b/Env-A/bin/python"
"$env_python" -c 'import importlib.metadata as m; print({x:m.version(x) for x in ("torch","dgl","alignn","jarvis-tools","pymatgen")})' >audit/alignn_environment.log
"$env_python" src/alignn_panel.py >audit/alignn.log 2>&1
