#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
"$1" - <<'PY'
from importlib.metadata import version, PackageNotFoundError
from platform import python_version
print("Python",python_version())
for name in ("torch","dgl","jarvis-tools","pymatgen","alignn","numpy","scipy","scikit-learn"):
    try:
        print(name,version(name))
    except PackageNotFoundError:
        print(name,"not installed")
PY
