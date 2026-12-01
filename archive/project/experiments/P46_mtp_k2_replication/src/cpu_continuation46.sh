#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P46"
exec 9>"$P46/runtime/cpu_resume.lock"
flock -n 9
sha256sum --quiet -c config/cpu_resume.sha256
src/eval46_cpu_resume.sh > logs/reconstruction_cpu_resume.log 2>&1
src/finalize46.sh
