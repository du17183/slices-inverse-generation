#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$dir"
test -s README.md && test -s manifests/integrity_receipt.json && test -s figures/P82_response_curves.pdf
find . -name runtime -prune -o -type f ! -name '*.partial' ! -name 'SHA256SUMS' ! -name '*.lock' -print0 |
    xargs -0 -r -P8 -n24 sha256sum |
    LC_ALL=C sort -k2 > SHA256SUMS.partial
mv SHA256SUMS.partial SHA256SUMS
printf 'Sealed %s evidence files\n' "$(wc -l < SHA256SUMS)"
