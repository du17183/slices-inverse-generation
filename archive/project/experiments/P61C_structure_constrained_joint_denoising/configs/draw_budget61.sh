#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
export MPLCONFIGDIR="$PWD/.runtime/cache/mpl"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$MPLCONFIGDIR"
fig_py=@WORKSPACE@/mattergen_nature_figure_env/bin/python
figure_tools=@LOCAL_PATH@/.codex/skills/nature-figure/scripts
"$fig_py" -B src/plot_budget61.py
"$fig_py" -B "$figure_tools/audit_pdf_text.py" figures/P61C_online_budget.pdf --json > logs/figure_pdf_text_qa.json
"$fig_py" -B "$figure_tools/audit_figure_collisions.py" figures/P61C_online_budget.pdf --json-out figures/P61C_online_budget.collision.json --overlay-pdf figures/P61C_online_budget.collision.pdf
