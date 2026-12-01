#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
source p53_copy/src/env.sh
exec > >(tee "$root/logs/p53_replay.log") 2>&1
set -x
hostname
"$P53_PY" --version
"$P53_PY" -c 'from importlib.metadata import version; print({x: version(x) for x in ("numpy", "scipy", "scikit-learn", "pymatgen", "networkx")})'
env | sort | grep -E '^(CUDA_VISIBLE_DEVICES|SLICES_DEVICE|P53|ROOT|OMP_NUM_THREADS|PYTHONHASHSEED|TMPDIR|PYTHONPATH|XDG_CACHE_HOME)='
cd p53_copy
for name in sensitivity53 r3_prior53 verify53; do
    "$P53_PY" -u "src/$name.py"
done
