#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env_new.sh"
cd "$NEW_HOME"
test "$(hostname)" = compute-2
exec 7>runtime/remaining_pilot.lock
flock -n 7
other="$EXP/P89_fixedcoverage_multiseed_validation"
end=$((SECONDS+7200))
while ! test -s "$other/runtime/c0_complete.json"; do
  if flock -n "$other/runtime/dispatch.lock" true; then
    echo "P89 runner exited before closing its GPU panels. Wait for outcome of diagnostic."
    exit 74
  fi
  test "$SECONDS" -lt "$end"
  sleep 5
done
sha256sum -c --quiet manifests/protocol_top.sha256
"$X76_PY" -u - <<'PY'
from dispatch import gpu
from run_panel import TOP, read
for arm in ("PRA","HET","FEPT"):
    assert read(TOP/"manifests"/f"cuda_{arm}.json")["status"]=="PASS"
cfg=read(TOP/"runs/9201/configs/protocol.json")
for arm in cfg["arms"]:
    p=TOP/"runs/9201/training"/arm/"done.json"
    if not p.exists():
        gpu(9201,"train",arm,cfg["train_cards"][arm],850)
    else:
        assert read(p)["total_updates"]==2000
PY
"$X76_PY" -u src/dispatch.py panels
"$X76_PY" -u src/heldout.py
"$X76_PY" -u src/results.py
