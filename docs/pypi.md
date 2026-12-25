# moloverlay

moloverlay overlays 3D molecular shapes on Apple Silicon GPUs. It reuses prepared conformer libraries and supports RDKit-compatible shape and pharmacophore color scores.

## Install

Use an Apple Silicon Mac with macOS 13 or later and Python 3.11 through 3.14.

```sh
python -m pip install 'moloverlay[rdkit]'
```

The `rdkit` extra enables SDF and RDKit molecule input and output, and `parquet` adds Parquet score-table export. Install `moloverlay` for NumPy-based workflows that use prepared `.shapes` files.

## Screen a library

Supply SDF files with 3D coordinates. Use the same library file for preparation and aligned SDF export.

```sh
moloverlay prepare library.sdf.gz library.shapes
moloverlay screen query.sdf library.shapes --top-k 10 --csv hits.csv \
	--sdf hits.sdf --source library.sdf.gz
```

Use `moloverlay serve --help` to run a single-archive resident or multi-shard screening server. In Python, use `ShapeSet` to prepare or load conformer libraries, `ShapeQuery` to wrap a single conformer or load a saved `.sq` query, `overlay` to align conformers, and `screen` to get ranked hits.

## License

moloverlay is MIT licensed and bundles third-party notices in `THIRD_PARTY_LICENSES` for statically linked `nanobind` (BSD-3-Clause) and `tsl::robin_map` (MIT), atom radii and default pharmacophore SMARTS derived from RDKit `PubChemShape.cpp` (BSD-3-Clause), and the public-domain NCBI `pubchem-align3d` search algorithm.
