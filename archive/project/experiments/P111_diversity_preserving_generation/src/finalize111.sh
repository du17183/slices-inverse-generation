#!/usr/bin/env bash
set -euo pipefail
export P111_RUNTIME="$PWD/src/runtime.sh" CUDA_VISIBLE_DEVICES=""
source "$P111_RUNTIME"
limit=2250
began="$SECONDS"
while [[ ! -s data/test/selection_timing.json ]]; do
  if (( SECONDS-began>limit )); then exit 5; fi
  for f in logs/test_lease.log logs/test_gpu.log logs/test_p96.log logs/test_p0.log logs/test_alignn.log logs/test_metrics.log logs/test_selection.log; do
    if [[ -f "$f" ]] && grep -q 'Traceback (most recent call last)' "$f"; then exit 3; fi
  done
  if [[ -s manifests/test_lease.json ]] && ! grep -q '"status": "PASS"' manifests/test_lease.json; then exit 3; fi
  sleep 5
done
"$PY111" -B -u src/stats111.py >logs/test_stats.log 2>&1 &
p="$!"
"$PY111" -B -u src/global111.py >logs/test_global.log 2>&1
wait "$p"
run_c0=0
sha256sum -c manifests/C0_protocol.sha256
if "$PY111" -B -u src/confirm_c0.py gate >logs/C0_gate.log 2>&1; then
  if "$PY111" -B -u src/confirm_c0.py lease >logs/C0_lease.log 2>&1; then
    run_c0=1
  fi
fi
if (( run_c0 )); then
  cleft=$("$PY111" -c "import json; print(max(1,int(json.load(open('manifests/C0_gate.json'))['cpu_left'])))")
  if timeout --kill-after=8s "$cleft" bash -c '"$1" -B -u src/reconstruct111.py C0_confirmation >logs/C0_p96.log 2>&1 && "$2" -B -u src/property111.py C0_confirmation alignn >logs/C0_alignn.log 2>&1 && "$1" -B -u src/confirm_c0.py analyze >logs/C0_analysis.log 2>&1' _ "$PY111" "$ALIGNN_PY"; then
    echo 'C0 complete'
  else
    "$PY111" -c 'import json; open("manifests/C0_result.json","w").write(json.dumps(dict(status="STOP",remark="独立支线的 CPU 后端失败或超出剩余墙钟，保留部分结果，未应用统计裁决。"),ensure_ascii=False)+"\n")'
  fi
fi
"$PY111" -B src/report111.py
