#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env85.sh"
cd "$P85_HOME"
test "$(hostname)" = compute-2
state() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" > runtime/canon_recheck_status.txt; }
trap 'rc=$?; if (( rc )); then state STOP "$rc"; fi' EXIT
state "CPU_CHECK; waiting for other arms before shared GPU6"
"$X76_PY" - <<'PY'
import torch
from validation85 import OUT,dump,check
torch.set_num_threads(1)
r=check("Canon","cpu",OUT/"runtime/canon_final_temporary.pt")
assert r["status"]=="PASS" and not any(x.endswith(".bias") for x in r["adapter_names"])
dump(OUT/"manifests/cpu_check_Canon_final.json",r)
PY
for _ in $(seq 1 240); do
    if test -s logs/training_complete.txt; then break; fi
    if rg -q ' STOP ' runtime/background_status.txt; then exit 3; fi
    sleep 5
done
test -s logs/training_complete.txt
state BENCHMARK
"$X76_PY" -u src/lease85.py 6 130 train85.py benchmark_canon >>logs/benchmark_Canon_final.log 2>&1
python3 - <<'PY'
import json
x=json.load(open("manifests/benchmark_Canon_final.json"))["arms"]["Canon"]
assert x["status"]=="PASS" and all(not n.endswith(".bias") for n in x["engineering"]["adapter_names"])
PY
state TRAINING
"$X76_PY" -u src/lease85.py 6 472 train85.py train Canon >>logs/train_Canon_final.log 2>&1
test -s training/Canon/done.json
state COMPLETE
exec bash src/eval85.sh
