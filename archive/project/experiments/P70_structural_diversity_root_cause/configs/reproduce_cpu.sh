#!/usr/bin/env bash
# Run on compute-1 using the existing read-only inputs.
set -Eeuo pipefail
source "$(dirname "$0")/env.sh"
for frozen in manifests/*.sha256; do
    sha256sum --quiet -c "$frozen"
done
python -m unittest discover -s tests
python src/ingest70.py
python src/stats70.py
python src/graph_crosscheck70.py
python src/supplement70.py
python src/legality70.py
python src/admission70.py
python src/reports70.py
