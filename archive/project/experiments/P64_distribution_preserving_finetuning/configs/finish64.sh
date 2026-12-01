#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
test "$(hostname -s)" = compute-2
export CUDA_VISIBLE_DEVICES=
exec 8>".runtime/finish.lock"
flock -n 8
stamp="$(date +%s)"
while [[ ! -s logs/develop_exit.txt ]]; do
    test ! -e STOP_ALL
    test "$(( $(date +%s) - stamp ))" -lt 3600
    sleep 10
done
test "$(cat logs/develop_exit.txt)" = 'gpu0=0 gpu5=0 cpu=0'
sha256sum -c --quiet configs/develop.sha256 configs/development_analysis.sha256
bash configs/analysis_stage.sh develop
python -B -u src/select64.py develop > logs/development_selection.log 2>&1
if python -B -c 'from p64 import read; import sys; sys.exit(not read("manifests/development_gate.json")["layer_gate"])'; then
    python -B -u src/plan64.py layer > logs/layer_freeze.log 2>&1
    bash configs/run_stage.sh layer
    bash configs/analysis_stage.sh layer
    python -B -u src/select64.py layer
fi
python -B -u src/plan64.py formal > logs/confirmation_freeze.log 2>&1
bash configs/run_stage.sh formal
bash configs/analysis_stage.sh formal
test -f src/report64.py
python -B -u src/report64.py > logs/report.log 2>&1
(cd ../P63_eml_multiseed_mechanism_attribution && sha256sum -c --quiet configs/formal.sha256 configs/generation.sha256)
sha256sum -c --quiet configs/develop.sha256 configs/formal.sha256 configs/development_analysis.sha256
touch logs/pipeline_complete
python -B -u src/hash64.py > .runtime/hash.log 2>&1
