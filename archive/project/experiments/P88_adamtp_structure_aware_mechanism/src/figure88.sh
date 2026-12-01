#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env88.sh"
cd "$P88_HOME"
export P88_FIGURE_AUDIT_DIR=@LOCAL_PATH@/.codex/skills/nature-figure/scripts
plotpython=@WORKSPACE@/mattergen_nature_figure_env/bin/python
"$plotpython" "$P88_FIGURE_AUDIT_DIR/validate_figure.py" src/plot_entropy88.py
"$plotpython" src/plot_entropy88.py
"$plotpython" "$P88_FIGURE_AUDIT_DIR/audit_pdf_text.py" figures/P88_entropy_by_role.pdf --min-pt 5 --json > figures/P88_text_audit.json
"$plotpython" "$P88_FIGURE_AUDIT_DIR/audit_figure_collisions.py" figures/P88_entropy_by_role.pdf --json-out figures/P88_collision_audit.json
