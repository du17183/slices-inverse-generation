#!/usr/bin/env bash
set -euo pipefail
case "$1" in
 0) selected=(A0 A2 A3);;
 5) selected=(A1 B2 B3);;
 *) exit 2;;
esac
for arm in "${selected[@]}"; do
    python -B -u src/train62.py train "$arm"
done
