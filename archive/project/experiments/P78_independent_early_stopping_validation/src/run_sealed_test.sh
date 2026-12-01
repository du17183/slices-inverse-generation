#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env78.sh"
cd "$P78_HOME"
for _ in $(seq 1 720); do
    if [[ -f manifests/test_freeze.sha256 ]]; then break; fi
    sleep 3
done
sha256sum -c --quiet manifests/P78_checkpoint_selection.sha256
sha256sum -c --quiet manifests/test_freeze.sha256
sha256sum -c --quiet manifests/pipeline_resumed.sha256
case "$1" in
    5|6)
        mapfile -t planned < <(python3 - "$1" <<'PY'
import json,sys
card=sys.argv[1]
v=json.load(open("configs/test_dispatch.json"))
items=v["cases"][card]
assert items
print(v["per_card_lease_s"][card])
print(*items,sep="\n")
PY
)
        if [[ "$1" = 5 ]]; then export CUDA_VISIBLE_DEVICES=GPU-REDACTED; fi
        if [[ "$1" = 6 ]]; then export CUDA_VISIBLE_DEVICES=GPU-REDACTED; fi
        exec "$X76_PY" -u src/lease78.py "$1" "${planned[0]}" generate78.py test "${planned[@]:1}" ;;
    reconstruction)
        export CUDA_VISIBLE_DEVICES=
        exec "$X76_PY" -u src/cpu78.py reconstruction test ;;
    alignn)
        export CUDA_VISIBLE_DEVICES=
        exec @WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python -u src/cpu78.py alignn test ;;
    stats)
        export CUDA_VISIBLE_DEVICES=
        for _ in $(seq 1 600); do
            if [[ -f test/evaluators/receipt_78.json ]]; then exec "$X76_PY" -u src/stats78.py test; fi
            sleep 3
        done
        exit 1 ;;
    *) exit 2 ;;
esac
