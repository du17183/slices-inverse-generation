#!/usr/bin/env bash
set -u -o noclobber
cd @EARLY_EXPERIMENTS_ROOT@/20261121_compute-1_pgcd_p1
while IFS=' ' read -r label url; do
  code=0
  curl -LfsS --connect-timeout 6 --max-time 18 --max-filesize 6291456 "$url" >"audit/remote/$label.json" 2>"audit/remote/$label.error" || code=$?
  printf '%s\t%s\t%s\n' "$label" "$code" "$url"
done <<'URLS'
paper_PLUS_repo https://api.github.com/repos/wbnbb/SLICES-PLUS
paper_PLUS_contents https://api.github.com/repos/wbnbb/SLICES-PLUS/git/trees/HEAD?recursive=1
paper_PLUS_release https://api.github.com/repos/wbnbb/SLICES-PLUS/releases
paper_PLUS_dev_branches https://api.github.com/repos/wbnbb/SLICES-PLUS/branches
paper_zenodo_slices_plus https://zenodo.org/api/records/14016627
paper_zenodo_mattergpt https://zenodo.org/api/records/16879675
author_yan_mattergpt_repo https://api.github.com/repos/YanChen32/MatterGPT
author_yan_mattergpt_tree https://api.github.com/repos/YanChen32/MatterGPT/git/trees/HEAD?recursive=1
author_yan_mattergpt_release https://api.github.com/repos/YanChen32/MatterGPT/releases
UNVERIFIED_yuannang_fork_tree https://api.github.com/repos/YuanNang/MatterGPT/git/trees/HEAD?recursive=1
URLS
