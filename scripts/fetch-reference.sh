#!/usr/bin/env bash
# Download the reference implementations metal-rocs is ported from and tested against.
# Both are read-only references. Never build or run them.
#   pubchem-align3d  NCBI, public domain, the algorithm metal-rocs ports.
#   PubChemShape     RDKit, BSD-3, the wrapper rdShapeAlign calls. Holds the Bondi radius table.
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
