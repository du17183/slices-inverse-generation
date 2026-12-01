#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SECONDS=0
while true; do
    ready=1
    for stamp in reconstruction_done reconstruction_tail_done ALIGNN_done P0_done matching_done condition_swap_done gpu_generation_summary; do
        if ! test -f "manifests/$stamp.json"; then
            ready=0
        fi
    done
    if test "$ready" -eq 1; then
        break
    fi
    if test "$SECONDS" -ge 7200; then
        exit 124
    fi
    sleep 5
done
bash src/close97.sh
