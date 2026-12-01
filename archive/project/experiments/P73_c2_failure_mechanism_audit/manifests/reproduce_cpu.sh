#!/usr/bin/env bash
# A fresh sibling of the delivery in experiments/ preserves its history and relative paths.
source "$(dirname "${BASH_SOURCE[0]}")/cpu_env.sh"
if [[ -e SHA256SUMS ]]; then
    echo "Use a fresh sibling directory with manifests/ and src/ copied before replay." >&2
    exit 1
fi
sha256sum --quiet -c manifests/protocol.sha256
sha256sum --quiet -c manifests/analysis_code.sha256
mkdir -p source_audit failure_funnel c2_state_machine prefix_replay feasibility_verifier paired_analysis statistics figures logs reports
for stage in audit73 stats73 verify_feasibility73 backend_contract73 report73 seal73; do
    python "src/$stage.py" 2>&1 | tee "logs/replay_$stage.log"
done
