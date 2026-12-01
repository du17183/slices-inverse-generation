#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while IFS=$'\t' read -r pkg ver filename expected digest; do
  if [[ "$pkg" == package ]]; then continue; fi
  dest="runtime/downloads/${filename##*/}"
  if [[ -f "$dest" ]] && printf '%s  %s\n' "$digest" "$dest" | sha256sum -c --status -; then
    printf '%s\t%s\tverified existing\n' "$pkg" "$ver"
    continue
  fi
  got=0
  for endpoint in "https://archive.ubuntu.com/ubuntu" "https://security.ubuntu.com/ubuntu"; do
    url="$endpoint/$filename"
    if curl --fail --silent --show-error --location --connect-timeout 6 --max-time 100 --max-filesize "$expected" --output "$dest.part" "$url"; then
      test "$(wc -c < "$dest.part")" -eq "$expected"
      printf '%s  %s\n' "$digest" "$dest.part" | sha256sum -c --status -
      mv -- "$dest.part" "$dest"
      printf '%s\t%s\t%s\t%s\n' "$pkg" "$ver" "$url" "$expected"
      got=1
      break
    fi
  done
  test "$got" -eq 1
done < audit/package_lock.tsv
