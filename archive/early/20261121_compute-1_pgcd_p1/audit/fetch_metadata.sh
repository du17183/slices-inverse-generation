#!/usr/bin/env bash
set -u
cd @EARLY_EXPERIMENTS_ROOT@/20261121_compute-1_pgcd_p1
set -o noclobber
while IFS=' ' read -r label url; do
  code=0
  curl -LfsS --connect-timeout 6 --max-time 15 --max-filesize 2097152 \
     -D "audit/remote/$label.headers" "$url" \
     >"audit/remote/$label.body" 2>"audit/remote/$label.error" || code=$?
  printf '%s\t%s\t%s\n' "$label" "$code" "$url"
done <<'URLS'
release_v402 https://api.github.com/repos/xiaohang007/SLICES/releases/tags/v4.0.2
release_all https://api.github.com/repos/xiaohang007/SLICES/releases?per_page=100
github_v402_model_tree https://api.github.com/repos/xiaohang007/SLICES/contents/MatterGPT/1_train_generate/model?ref=v4.0.2
github_tags https://api.github.com/repos/xiaohang007/SLICES/tags?per_page=100
hf_refs https://huggingface.co/api/models/xiaohang07/MatterGPT/refs
hf_commits https://huggingface.co/api/models/xiaohang07/MatterGPT/commits/main
hf_current_tree https://huggingface.co/api/models/xiaohang07/MatterGPT/tree/main?recursive=true&expand=true
hf_upload_tree https://huggingface.co/api/models/xiaohang07/MatterGPT/tree/4475574?recursive=true&expand=true
hf_config https://huggingface.co/xiaohang07/MatterGPT/raw/4475574/config.json
hf_vocab https://huggingface.co/xiaohang07/MatterGPT/raw/4475574/Voc_prior
hf_wrapper https://huggingface.co/xiaohang07/MatterGPT/raw/4475574/mattergpt_wrapper.py
hf_model_source https://huggingface.co/xiaohang07/MatterGPT/raw/4475574/model.py
hf_author_models https://huggingface.co/api/models?author=xiaohang07&limit=100
hf_demo_tree https://huggingface.co/api/spaces/xiaohang07/MatterGPT_CPU/tree/main?recursive=true
URLS
