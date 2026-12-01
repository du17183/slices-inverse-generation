#!/usr/bin/env bash
P100_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P100_PROJ="$(dirname "$(dirname "$P100_HERE")")"
P100_P93="$(dirname "$P100_HERE")/P93_pra_k2_synergy_validation"
source <(sed '/^mkdir -p/d; s|^export NEW_HOME=.*|export NEW_HOME="'"$P100_P93"'"|' "$P100_P93/src/env.sh")
export P100_HERE PY100="$P100_PROJ/environment/.venv/bin/python"
export PYTHONPATH="$P100_HERE/src:$PYTHONPATH"
export TMPDIR="$P100_HERE/runtime/tmp" XDG_CACHE_HOME="$P100_HERE/runtime/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NEQUIP_CACHE_DIR="$XDG_CACHE_HOME/nequip" TORCH_HOME="$XDG_CACHE_HOME/torch" DGLDEFAULTDIR="$XDG_CACHE_HOME/dgl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$NEQUIP_CACHE_DIR" "$TORCH_HOME" "$DGLDEFAULTDIR"
