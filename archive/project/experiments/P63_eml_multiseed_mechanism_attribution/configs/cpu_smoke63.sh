#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=
exec python -B -u src/reconstruction_smoke63.py
