# Rank library hits

Screen a 3D query against a prepared library and return the strongest matches in rank order.

## Sub-features

- `rank-stdout` returns a CSV table to the terminal.
- `rank-tables` writes CSV and optional Parquet files.
- `rank-shards` screens multiple archives as one ranked library.
- `rank-python` returns ranked hits from resident shapes or archive paths.

## How to get to it (user POV)

- In a terminal, run `metalrocs screen QUERY DATABASE` with one archive or a list of archive paths in shard order.
- In Python, call `screen(queries, database)` with a `ShapeSet` or an iterable of paths.

## Driving it with the CLI and Python

Use the single archive and 3D query from Launch. Compare the stdout and file outputs, then repeat with a sharded library and the Python entry point.

```bash
record rank-stdout "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/library.mrocs" --top-k 2
record rank-tables "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/library.mrocs" --top-k 2 \
  --csv "$MR_EVIDENCE/hits.csv" --parquet "$MR_EVIDENCE/hits.parquet"
record rank-shard-prepare "$MR_CLI" prepare "$MR_WORK/library.sdf" "$MR_WORK/rank-shards" --shard-size 1
record rank-shards "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/rank-shards"/part-*.mrocs --top-k 2
record rank-readback "$MR_PY" -c '
import csv
import math
import sys
from pathlib import Path
import pyarrow.parquet as parquet
from metalrocs import ShapeSet, screen

work, evidence = map(Path, sys.argv[1:])

def csv_rows(filename):
    with (evidence / filename).open(newline="") as handle:
        return list(csv.DictReader(handle))

rows = csv_rows("rank-stdout.stdout")
assert rows == csv_rows("hits.csv")
columnar = parquet.read_table(evidence / "hits.parquet").to_pylist()
assert len(rows) == len(columnar) == 2
for rank, (row, stored) in enumerate(zip(rows, columnar), start=1):
    assert int(row["rank"]) == stored["rank"] == rank
    assert row["name"] == stored["name"]
    assert float(row["score"]) == stored["score"] == float(row["tanimoto_combo"])
assert rows[0]["name"] == "matched-diol" and int(rows[0]["mol_index"]) == 1
assert math.isclose(float(rows[0]["shape_tanimoto"]), 1.0, abs_tol=1e-4)
assert float(rows[0]["score"]) > float(rows[1]["score"])

sharded = csv_rows("rank-shards.stdout")
assert len(sharded) == 2
assert sharded[0]["name"] == "matched-diol" and sharded[0]["shard_index"] == "1"
query = ShapeSet.from_sdf(work / "query.sdf")
archive = work / "library.mrocs"
paths = sorted((work / "rank-shards").glob("part-*.mrocs"))
for database, expected_shard in ((ShapeSet.load(archive, mmap=True), 0), ([archive], 0), (paths, 1)):
    hits = screen(query, database, top_k=2)
    assert [hit.name for hit in hits] == [row["name"] for row in rows]
    assert hits[0].shard_index == expected_shard
    assert math.isclose(hits[0].score, float(rows[0]["score"]), abs_tol=1e-5)
    print(f"Python hits from shard {expected_shard}: {[(hit.name, hit.score) for hit in hits]}")
' "$MR_WORK" "$MR_EVIDENCE"
```

The top hit must be `matched-diol`, with shape Tanimoto near `1`, in all three CLI tables and through Python. The sharded runs identify it in shard 1.

## Gotchas

- Score order depends on `--by` and `--fusion`. This recipe uses the CLI defaults of combo and max fusion.
- Supply an iterable for Python archive input, even for one path. Keep conformers of one molecule together when testing molecule-level reduction.
- The baseline has one query and one conformer per molecule. Use multi-query or multi-conformer fixtures when verifying fusion or `--per-conformer`.
