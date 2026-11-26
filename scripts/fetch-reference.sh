#!/usr/bin/env bash
set -euo pipefail
dest="${1:-$(cd "$(dirname "$0")/.." && pwd)/reference}"
sha=daefab3
rdkit_tag=Release_2026_09_2
mkdir -p "$dest/pubchem-align3d"
curl -sfL "https://github.com/ncbi/pubchem-align3d/archive/$sha.tar.gz" \
  | tar xz -C "$dest/pubchem-align3d" --strip-components 1
for f in PubChemShape.cpp PubChemShape.hpp; do
  curl -sfL -o "$dest/$f" "https://raw.githubusercontent.com/rdkit/rdkit/$rdkit_tag/External/pubchem_shape/$f"
done
echo "reference sources in $dest"
