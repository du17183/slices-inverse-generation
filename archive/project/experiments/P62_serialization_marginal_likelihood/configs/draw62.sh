#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES= MPLCONFIGDIR="$PWD/.runtime/cache/mpl"
mkdir -p "$MPLCONFIGDIR"
fig_py=@WORKSPACE@/mattergen_nature_figure_env/bin/python
fig_tools=@LOCAL_PATH@/.codex/skills/nature-figure/scripts
"$fig_py" -B "$fig_tools/validate_figure.py" src/plot62.py > logs/figure_source_qa.log
"$fig_py" -B src/plot62.py
"$fig_py" -B "$fig_tools/audit_pdf_text.py" figures/P62_C2_novel_yield.pdf --json > logs/figure_text_qa.json
"$fig_py" -B "$fig_tools/audit_figure_collisions.py" figures/P62_C2_novel_yield.pdf --json-out figures/P62_C2_novel_yield.audit.json
