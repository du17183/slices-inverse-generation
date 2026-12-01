P8_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P7_ROOT="$(dirname "$P8_ROOT")/20261121_compute-1_sli2cry_p7"
source "$P7_ROOT/sgal/configs/cpu_env.sh"
export P8_ROOT P8_PY="$P7_PY"
export PYTHONPATH="$P8_ROOT/src:$PYTHONPATH"
export TMPDIR="$P8_ROOT/runtime/tmp" XDG_CACHE_HOME="$P8_ROOT/runtime/cache" MPLCONFIGDIR="$P8_ROOT/runtime/mpl"

