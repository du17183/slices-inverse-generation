#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P34"
for i in $(seq 1 390); do
  if [[ -s data/map_audit_receipt.json ]] && rg -q 'GPU release snapshot' logs/map_audit_resource.log; then
    break
  fi
  if rg -q 'GPU release snapshot' logs/map_audit_resource.log && [[ ! -s data/map_audit_receipt.json ]]; then
    echo "A/audit ended before an admissible receipt"
    exit 4
  fi
  sleep 3
done
test -s data/map_audit_receipt.json
rg -q 'GPU release snapshot' logs/map_audit_resource.log
"$P34_PY" - <<'PY'
import json
r=json.load(open('data/fresh_reward_gate.json'))
assert r['passed'] and r['selected']=='C0'
assert json.load(open('data/grpo_math_cpu.json'))['passed']
assert json.load(open('data/grpo_policy_cpu.json'))['passed']
PY
sha256sum src/{grpo_math34,grpo_pilot34,gen34}.py data/{fresh_reward_gate,grpo_math_cpu,grpo_policy_cpu}.json >config/grpo_gate.sha256
bash src/launch.sh grpo
