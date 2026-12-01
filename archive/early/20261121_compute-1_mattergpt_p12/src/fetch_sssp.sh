#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source_url=https://archive.materialscloud.org/records/rcyfm-68h65/files
for type in json tar.gz; do
  filename="SSSP_1.3.0_PBE_precision.$type"
  dest="runtime/downloads/$filename"
  case "$type" in
    json) digest=1692c5c9ce89e1c7c783f8f0eee0cbfa ; limit=25000 ;;
    tar.gz) digest=fde94756886f32ada7bf597547557eb5 ; limit=65000000 ;;
  esac
  if [[ -f "$dest" ]] && printf '%s  %s\n' "$digest" "$dest" | md5sum -c --status -; then continue; fi
  curl --fail --silent --show-error --location --connect-timeout 8 --max-time 150 --max-filesize "$limit" --output "$dest.part" "$source_url/$filename?download=1"
  printf '%s  %s\n' "$digest" "$dest.part" | md5sum -c --status -
  mv -- "$dest.part" "$dest"
  sha256sum "$dest"
done
