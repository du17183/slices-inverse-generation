#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env82.sh"
cd "$P82_HOME"
test "$(hostname)" = compute-2
export CUDA_VISIBLE_DEVICES=
export NATURE_FIGURE_SCRIPTS="$P82_HOME/runtime/figure_tools"
status_path=runtime/background_status.txt
stage=waiting
status() {
    printf '%s %s %s\n' "$(date -Iseconds)" "$1" "$stage" > "$status_path.partial"
    mv "$status_path.partial" "$status_path"
}
onexit() {
    local code=$?
    if (( code )); then status "STOP_$code"; else status COMPLETE; fi
}
trap onexit EXIT
status RUNNING
for _ in $(seq 1 360); do
    if test -s logs/reports_complete.txt; then break; fi
    kill -0 "$(cat logs/report_driver.pid)" 2>/dev/null || {
        printf '%s Report coordinator ended without a completion marker\n' "$(date -Iseconds)"
        exit 2
    }
    sleep 10
done
test -s logs/reports_complete.txt

stage=device_release
status RUNNING
{
  hostname
  date -Iseconds
  nvidia-smi -i 0,6 --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
  nvidia-smi -i 0,6 --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits
} > logs/final_device_contexts.txt.partial
mv logs/final_device_contexts.txt.partial logs/final_device_contexts.txt
python3 - <<'PY'
from pathlib import Path
import json,re
history={q["pid"] for l in Path("logs/gpu_observations.jsonl").read_text().splitlines() if (q:=json.loads(l)).get("pid")}
live={int(a[1]) for l in Path("logs/final_device_contexts.txt").read_text().splitlines() if (a:=re.match(r"GPU-\S+, (\d+),",l))}
assert not (history&live), history&live
PY

stage=figures
status RUNNING
"$X76_PY" -u src/plot82.py
python3 "$NATURE_FIGURE_SCRIPTS/validate_figure.py" src/plot82.py --strict > figures/P82_static_qa.txt
for figure in P82_response_curves P82_property_distributions; do
   PYTHONPATH="$P82_HOME/runtime/pdf_deps:$PYTHONPATH" python3       "$NATURE_FIGURE_SCRIPTS/audit_pdf_text.py" "figures/$figure.pdf" --min-pt 5 --json > "figures/$figure.glyph.json"
   PYTHONPATH="$P82_HOME/runtime/pdf_deps:$PYTHONPATH" python3       "$NATURE_FIGURE_SCRIPTS/audit_figure_collisions.py" "figures/$figure.pdf" --json --strict > "figures/$figure.collision.json"
done

stage=seal
status RUNNING
"$X76_PY" -u src/index82.py
bash src/seal82.sh
rg '  \./(README\.md|reports/P82_|figures/P82_|manifests/[^/]+|logs/(gpu_budget\.json|final_device_contexts\.txt))' SHA256SUMS |
    sha256sum -c --quiet
stage=verified
