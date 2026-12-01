#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P46"
exec 9>"$P46/runtime/cpu_watchdog.lock"
flock -n 9
sha256sum --quiet -c config/cpu_watchdog.sha256
src/eval46_watchdog.sh > logs/reconstruction_watchdog.log 2>&1
src/finalize46.sh
