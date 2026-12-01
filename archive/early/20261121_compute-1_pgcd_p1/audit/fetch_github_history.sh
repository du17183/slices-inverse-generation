#!/usr/bin/env bash
set -u -o noclobber
cd @EARLY_EXPERIMENTS_ROOT@/20261121_compute-1_pgcd_p1
repo=https://api.github.com/repos/xiaohang007/SLICES
for tag in v4.0.2 v4.0.0 v3.3.0 v3.2.0 v3.1.0 v3.0.1 v2.2.0 v2.0.0; do
  code=0
  curl -LfsS --connect-timeout 6 --max-time 15 --max-filesize 6291456 \
    "$repo/git/trees/$tag?recursive=1" >"audit/remote/git-tree-$tag.json" 2>"audit/remote/git-tree-$tag.error" || code=$?
  printf '%s\t%s\n' "$tag" "$code"
done
code=0
curl -LfsS --connect-timeout 6 --max-time 15 --max-filesize 4096 \
 'https://raw.githubusercontent.com/xiaohang007/SLICES/v4.0.2/MatterGPT/1_train_generate/model/1.txt' >audit/remote/model_1_headnote.txt 2>audit/remote/model_1_headnote.error || code=$?
printf '%s\t%s\n' 'model_1.txt' "$code"
