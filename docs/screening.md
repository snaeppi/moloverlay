# Screen a conformer library

Install the `rdkit` extra to read molecules and export aligned structures. Include `parquet` if you want Parquet score tables.

```sh
python -m pip install "moloverlay[rdkit,parquet] @ git+https://github.com/snaeppi/moloverlay.git"
```

## Prepare and screen from the command line

Prepare 3D structures from SDF, gzipped SDF, or 3D CXSMILES. Use `.smi`, `.smiles`, or `.cxsmiles` (optionally with `.gz`) for CXSMILES input. Generate conformers before preparing a library.

```sh
moloverlay prepare library.sdf.gz library.shapes
moloverlay screen query.sdf library.shapes --top-k 25 --csv hits.csv \
	--sdf hits.sdf --source library.sdf.gz
```

Use `--parquet hits.parquet` for a Parquet table. If you omit all output flags, the command writes CSV to standard output. The aligned SDF contains the fused score, the representative shape and color scores, and the query and shard indices. The `--source` input provides the original molecule structures and record order for the export. For libraries prepared in Python with an atom subset, use `transforms=True` and `apply_transform` on the original molecules.

To prepare a library in batches, give `--shard-size` a target number of conformers and use a new directory for the output.

```sh
moloverlay prepare library.sdf.gz shards --shard-size 100000
moloverlay screen query.sdf shards/*.shapes --top-k 25 --csv hits.csv
```

Use one `--source` for shards prepared from the same library. For shards from separate inputs, repeat `--source` in archive order. Pass `--group-by _Name` or `--group-by PROPERTY` on SDF inputs to group conformers under one molecule index (disallowed on CXSMILES). In single-archive preparation all matching records share an index; with `--shard-size`, matching retained records must be consecutive to stay in one molecule index and shard (with `--skip-invalid`, skipped records do not split a group), and nonconsecutive repeated keys fail with an error and exit status `2` (`ShapeSet.iter_sdf` raises `ValueError` in Python). Use `--no-mmap` to copy archive arrays into memory instead of memory-mapping.

`moloverlay prepare` accepts `--force-field mills-dean` or a custom JSON file path (cannot be combined with `--shape-only`), `--gaussian exact`, `--group-by`, `--workers`, and `--skip-invalid`. `moloverlay screen` accepts SDF, 3D CXSMILES, prepared `.shapes` archives, and `.sq` `ShapeQuery` files as `QUERY`, automatically matches the database `force_field` and `gaussian` mode when preparing SDF or CXSMILES queries, and exposes `--by`, `--fusion`, `--opt-param`, `--color-gradient`, `--starts`, `--clash-weight`, `--w-shape`, `--w-color`, `--rrf-k`, `--max-preiters`, `--max-postiters`, and `--per-conformer`. When the query carries pocket exclusions, `clash_overlap` is written to the CSV, Parquet, and aligned SDF outputs.

## Rank and compare conformers in Python

Pass a resident `ShapeSet` or an iterable of archive paths to `screen`, with either a `ShapeSet` or a `ShapeQuery` as `queries`.

```python
from pathlib import Path

from moloverlay import ShapeSet, screen

queries = ShapeSet.from_sdf("query.sdf")
hits = screen(queries, sorted(Path("shards").glob("*.shapes")), top_k=25, by="combo")
for hit in hits:
	print(hit.shard_index, hit.conf_index, hit.mol_index, hit.name, hit.score)
```

The default keeps one hit per molecule. Set `per_molecule=False` to rank conformers separately. Conformer and molecule indices are local to each shard. Use `transforms=True` for the final hits' fit-to-query transforms. `ScreenHit` also exposes `clash_overlap` when querying with exclusions.

- `fusion="max"` takes each conformer's highest score across query conformers. `fusion="mean"` takes its average score. The highest scoring query provides the pose.
- `fusion="rrf"` ranks the whole library for each query and adds the reciprocal rank contributions (`1 / (rrf_k + rank)`). With molecule reduction enabled, each query contributes the molecule's best conformer. The best rank provides the pose. Exact RRF uses temporary disk space for the per-query rankings.
- `by` selects the ranking metric, `opt_param` controls how shape and color influence pose search, `color_gradient=True` adds the analytic color gradient to the line search when `opt_param < 1.0`, and `w_shape` / `w_color` scale `by="combo"` scores.
- `starts`, `clash_weight`, `max_preiters`, `max_postiters`, `chunk_size`, and `mmap` mirror the search and archive-loading controls.

Use `all_vs_all(database)` to iterate directed similarity blocks as `(query_slice, fit_slice, scores)`. Use `knn(database, 10)` to iterate `(query_slice, neighbor_indices, scores)` with each query's own conformer excluded.

```python
from moloverlay import ShapeSet, knn

database = ShapeSet.load("library.shapes", mmap=True)
for query_rows, neighbors, scores in knn(database, 10, by="shape"):
	print(query_rows, neighbors.shape, scores.shape)
```

## Query a library over HTTP

Start the server with one prepared archive kept resident in memory or multiple shards read from disk (pass `--no-mmap` to copy arrays into memory, and one shared `--source` or one per shard). It handles requests concurrently while serializing GPU work so `GET /health` responds without waiting for active screens, refreshes multi-shard metadata live on atomic shard updates, and returns HTTP `503` if shards become unreadable, incompatible, or change repeatedly mid-screen. It listens on loopback by default. Use `--host` to specify a LAN address.

```sh
moloverlay serve library.shapes --port 8765
```

Send SDF contents or a base64-encoded binary `.sq` query in a JSON request. The server accepts up to 32 SDF query records and a 1 MiB request body. Set `top_k` from 1 to 1,000 and `max_preiters` / `max_postiters` from 0 to 1,000.

```sh
python -c 'import json; from pathlib import Path; print(json.dumps({"sdf": Path("query.sdf").read_text(), "top_k": 10}))' \
	| curl --json @- http://127.0.0.1:8765/screen
```

The response has a `hits` array in rank order (including `"clash_overlap"` when querying with exclusions). Use `by`, `fusion`, `rrf_k`, `opt_param`, `color_gradient`, `w_shape`, `w_color`, `starts`, `clash_weight`, `max_preiters`, `max_postiters`, and `per_molecule` as in Python. Pass `exclusions` as a JSON list of `[x, y, z, radius, weight]` rows with a single SDF query; `exclusions` cannot be combined with `sq`. Request `"transforms": true` for the 4×4 transform on each hit. `GET /health` returns the total conformer count.

## Inspect aligned hits

To screen directly from PyMOL or ChimeraX, start the server with the original library input. Use the same file and record order that you used to prepare the archive.

```sh
moloverlay serve library.shapes --source library.sdf.gz --port 8765
```

Use [moloverlay_viewer.py](../scripts/moloverlay_viewer.py) from a repository checkout, or download the script. Give it a local SDF file containing one query with 3D coordinates. Both commands open the query and its aligned hits. Only the server needs RDKit or the library files.

In the PyMOL command line, run the script once to register `moloverlay_screen`.

```text
run /path/to/moloverlay_viewer.py
moloverlay_screen /path/to/query.sdf, 10, http://127.0.0.1:8765
```

In the ChimeraX command line, run the script with the query path.

```text
runscript /path/to/moloverlay_viewer.py /path/to/query.sdf 10 http://127.0.0.1:8765
```

Both commands default to 10 hits and `http://127.0.0.1:8765`. Set the server URL to your LAN address when the viewer runs on another computer.

To get aligned structures from your own HTTP client, add `"aligned_sdf": true` to the request. With `--source` configured, the response contains an `aligned_sdf` string alongside `hits`. The SDF records follow the hit order and include rank and score properties. The server reads the source records on each aligned SDF request.

You can also open `query.sdf` and a CLI-exported `hits.sdf` directly or use the notebook recipe. With multiple query records, compare each hit with the query identified by its zero-based `query_index` SD property. [View the top hit in a notebook](cookbook.md#view-the-top-hit-in-a-notebook)
