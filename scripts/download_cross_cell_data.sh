#!/usr/bin/env bash
set -euo pipefail

outdir="${1:-data/raw}"
mkdir -p "$outdir"
base="https://zenodo.org/records/13350497/files"

download() {
  local name="$1" md5_expected="$2"
  local path="$outdir/$name"
  curl -L --fail --retry 3 --continue-at - -o "$path" "$base/$name?download=1"
  local md5_actual
  if command -v md5sum >/dev/null 2>&1; then
    md5_actual="$(md5sum "$path" | awk '{print $1}')"
  else
    md5_actual="$(md5 -q "$path")"
  fi
  [[ "$md5_actual" == "$md5_expected" ]] || { echo "MD5 mismatch for $name" >&2; exit 1; }
}

download "ReplogleWeissman2022_K562_essential.h5ad" "d8cba17576d1a8afc0f7d71b79cad0f7"
download "ReplogleWeissman2022_rpe1.h5ad" "cc7f1ec50aeb3a3e1b4a6cfa713d80fa"

echo "Downloaded and verified K562-essential and RPE1-essential scPerturb files in $outdir"
