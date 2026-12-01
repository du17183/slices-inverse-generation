#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env81.sh"
cd "$P81_HOME"
export CUDA_VISIBLE_DEVICES=
for phase in dev test matched response; do
    test -s "$phase/analysis/cpu_receipt.json"
done
"$X76_PY" -u src/report81.py
"$X76_PY" -u src/verify81.py
"$X76_PY" -u src/plot81.py
python3 @LOCAL_PATH@/.codex/skills/nature-figure/scripts/validate_figure.py src/plot81.py > figures/P81_source_qa.txt
qa_dir=/tmp/qinyu_paper_review_20261108_2200/pdf_deps
PYTHONPATH="$qa_dir:$PYTHONPATH" python3 @LOCAL_PATH@/.codex/skills/nature-figure/scripts/audit_pdf_text.py figures/P81_scaling.pdf --min-pt 5 --json > figures/P81_glyph_qa.json
PYTHONPATH="$qa_dir:$PYTHONPATH" python3 @LOCAL_PATH@/.codex/skills/nature-figure/scripts/audit_figure_collisions.py figures/P81_scaling.pdf --json --strict > figures/P81_collision_qa.json
"$X76_PY" -u src/index81.py
