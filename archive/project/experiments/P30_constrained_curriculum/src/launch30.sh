#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P30"
phase="$1"
[[ "$phase" == A || "$phase" == B ]]
if [[ "$phase" == A ]]; then out="$ROOT/experiments/P30_constrained_decoding"; else out="$P30/curriculum"; fi
mkdir -p "$out/logs"
sha256sum --quiet -c config/preregistered.sha256
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits > "$out/logs/gpu_precheck.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits > "$out/logs/gpu_processes_before.csv"
card="$(awk -F', *' -v pref="${2:-}" '$2=="NVIDIA H20" && $4==0 && $5==0 && (pref=="" || $1==pref) {print $1; exit}' "$out/logs/gpu_precheck.csv")"
test -n "$card"
nvidia-smi -i "$card" --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits > "$out/logs/gpu_selected.csv"
IFS=', ' read -r index label model uuid used utilization < "$out/logs/gpu_selected.csv"
[[ "$index" == "$card" && "$label $model" == "NVIDIA H20" && "$used" == 0 && "$utilization" == 0 ]]
! grep -Fq "$uuid" "$out/logs/gpu_processes_before.csv"
finish() {
  rc=$?
  trap - EXIT
  nvidia-smi -i "$card" --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits > "$out/logs/gpu_processes_after.csv" || true
  echo "$rc" > "$out/logs/gpu_exit.txt"
  exit "$rc"
}
trap finish EXIT
export CUDA_VISIBLE_DEVICES="$uuid"
timeout --signal=TERM --kill-after=10s 1800s "$P30_PY" -u "src/route_${phase}30.py" "$uuid"
