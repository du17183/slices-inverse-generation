#!/usr/bin/env bash
# Run in a separate copy beside P72 under experiments/ to preserve the sealed delivery.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
if [[ -e SHA256SUMS ]]; then
    echo "Copy src, configs, manifests and figures/{coverage.py,README.md} into a fresh sibling directory before replay." >&2
    exit 1
fi
sha256sum --quiet -c manifests/{protocol,main_analysis_code,mechanism_code,cost_code,reporting_code}.sha256
mkdir -p composition compute_budget figures fixed_budget geometry historical_audit logs periodic_graph statistics structure_identity
for step in audit graphs budget mechanisms cost reports; do
    python "src/${step}72.py" | tee "logs/replay_${step}.log"
done

if [[ -n "${P72_FIGURE_PYTHON:-}" || -n "${NATURE_FIGURE_SCRIPTS:-}" ]]; then
    : "${P72_FIGURE_PYTHON:?Set the Python interpreter with Nature Figure plotting dependencies}"
    : "${NATURE_FIGURE_SCRIPTS:?Set the Nature Figure scripts directory}"
    export PYTHONPATH="$NATURE_FIGURE_SCRIPTS:$PYTHONPATH"
    "$P72_FIGURE_PYTHON" figures/coverage.py
    "$P72_FIGURE_PYTHON" "$NATURE_FIGURE_SCRIPTS/audit_figure_collisions.py" figures/coverage.pdf > figures/pdf_collisions.log
    "$P72_FIGURE_PYTHON" "$NATURE_FIGURE_SCRIPTS/audit_pdf_text.py" figures/coverage.pdf > figures/pdf_text.log
    python src/verify72.py
fi
