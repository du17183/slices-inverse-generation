#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env82.sh"
cd "$P82_HOME"
export CUDA_VISIBLE_DEVICES=
"$X76_PY" -u src/plot82.py
root=@LOCAL_PATH@/.codex/skills/nature-figure/scripts
qa=/tmp/qinyu_paper_review_20261108_2200/pdf_deps
python3 "$root/validate_figure.py" src/plot82.py --strict > figures/P82_static_qa.txt
for figure in P82_response_curves P82_property_distributions; do
   PYTHONPATH="$qa:$PYTHONPATH" python3 "$root/audit_pdf_text.py" "figures/$figure.pdf" --min-pt 5 --json       > "figures/$figure.glyph.json"
   PYTHONPATH="$qa:$PYTHONPATH" python3 "$root/audit_figure_collisions.py" "figures/$figure.pdf" --json --strict       > "figures/$figure.collision.json"
done
