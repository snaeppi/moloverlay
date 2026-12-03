# metal-rocs

metal-rocs overlays 3D molecular shapes on Apple Silicon GPUs. It reuses prepared conformer libraries and supports RDKit-compatible shape and pharmacophore color scores.

## Install

Use an Apple Silicon Mac with macOS 13 or later and Python 3.11 through 3.14.

```sh
python -m pip install 'metal-rocs[rdkit]'
```

The `rdkit` extra enables SDF and RDKit molecule input and output, and `parquet` adds Parquet score-table export. Install `metal-rocs` for NumPy-based workflows that use prepared `.mrocs` files.

## Screen a library

Supply SDF files with 3D coordinates. Use the same library file for preparation and aligned SDF export.

```sh
metalrocs prepare library.sdf.gz library.mrocs
metalrocs screen query.sdf library.mrocs --top-k 10 --csv hits.csv \
	--sdf hits.sdf --source library.sdf.gz
```

Use `metalrocs serve --help` to run a single-archive resident or multi-shard screening server. In Python, use `ShapeSet` or `ShapeQuery` to prepare or load conformers, `overlay` to align them, and `screen` to get ranked hits.
