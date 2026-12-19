# Rank library hits

Screen a 3D query (`ShapeSet`, `.sq` `ShapeQuery`, archive, SDF, or 3D CXSMILES) against a resident or sharded library and return the strongest hits in rank order.

## Sub-features

- `rank-stdout` returns a CSV table to standard output when no file output flags are passed.
- `rank-tables` writes CSV and optional Parquet files (including `clash_overlap` when queries carry exclusions).
- `rank-shards` screens multiple `.mrocs` (or `--no-mmap` `.npz`) archives in shard order and supports `--fusion rrf` / `mean`, `--rrf-k`, `--w-shape`/`--w-color`, `--starts`, `--clash-weight`, `--per-conformer`, and auto-matched query prep.
- `rank-python` runs Python `screen` (with optional `transforms=True`), `all_vs_all`, and `knn`.

## How to get to it (user POV)

- In a terminal, run `metalrocs screen QUERY DATABASE [DATABASE ...]`. Pass SDF, 3D CXSMILES, `.sq`, `.mrocs`, or `.npz` as `QUERY` (SDF/CXSMILES queries automatically match `force_field` and `gaussian` from the first database archive), plus `--top-k`, `--by`, `--fusion`, `--rrf-k`, `--w-shape`, `--w-color`, `--opt-param`, `--color-gradient`, `--starts`, `--clash-weight`, `--max-preiters`, `--max-postiters`, `--per-conformer`, `--no-mmap`, `--csv`, and `--parquet`.
- In Python, call `screen(queries, database, ...)` with a `ShapeSet` or `ShapeQuery` and a resident `ShapeSet` or iterable of paths; call `all_vs_all(database)` and `knn(database, k)` for conformer similarity matrices and neighbor tables.

## Driving it with the CLI and Python

Use the single archive and query from Launch, then drive multi-shard exact-Gaussian + Mills-Dean auto-matching, exact spooled RRF fusion, weighted combo scoring, `.sq` clash scoring, and `all_vs_all` / `knn`.

```bash
record rank-stdout "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/library.mrocs" --top-k 2
record rank-tables "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/library.mrocs" --top-k 2 \
  --csv "$MR_EVIDENCE/hits.csv" --parquet "$MR_EVIDENCE/hits.parquet"
record rank-shard-prepare "$MR_CLI" prepare "$MR_WORK/library.sdf" "$MR_WORK/rank-shards" --shard-size 1
record rank-shards "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/rank-shards"/part-*.mrocs --top-k 2

record rank-setup "$MR_PY" -c '
import sys
from pathlib import Path
from rdkit import Chem
from metalrocs import ColorForceField, ShapeQuery, ShapeSet

work = Path(sys.argv[1])
q_mol = Chem.SDMolSupplier(str(work / "query.sdf"), removeHs=False)[0]
lib_mols = list(Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False))
with Chem.SDWriter(str(work / "queries2.sdf")) as writer:
    writer.write(q_mol)
    writer.write(lib_mols[0])
with Chem.SDWriter(str(work / "multi.sdf")) as writer:
    for mol in (lib_mols[0], lib_mols[1], lib_mols[1], lib_mols[2]):
        writer.write(mol)
ff = ColorForceField.mills_dean()
q_exact = ShapeSet.from_sdf(work / "query.sdf", force_field=ff, gaussian="exact")
ShapeQuery(q_exact).with_receptor(q_mol, cutoff=4.0, weight=1.0).save(work / "query.sq")
' "$MR_WORK"

record rank-exact-prepare "$MR_CLI" prepare "$MR_WORK/multi.sdf" "$MR_WORK/exact-shards" \
  --shard-size 2 --force-field mills-dean --gaussian exact --group-by _Name
record rank-auto-rrf "$MR_CLI" screen "$MR_WORK/queries2.sdf" "$MR_WORK/exact-shards"/part-*.mrocs \
  --fusion rrf --rrf-k 10 --w-shape 2.0 --w-color 0.5 \
  --starts features --max-preiters 4 --max-postiters 10 --csv "$MR_EVIDENCE/rrf.csv"
record rank-per-conf "$MR_CLI" screen "$MR_WORK/queries2.sdf" "$MR_WORK/exact-shards"/part-*.mrocs \
  --fusion rrf --rrf-k 10 --per-conformer --top-k 4 --csv "$MR_EVIDENCE/per-conf.csv"
record rank-sq-clash "$MR_CLI" screen "$MR_WORK/query.sq" "$MR_WORK/exact-shards"/part-*.mrocs \
  --top-k 2 --opt-param 0.5 --color-gradient --clash-weight 0.25 --starts inertial \
  --csv "$MR_EVIDENCE/clash.csv" --parquet "$MR_EVIDENCE/clash.parquet"

record rank-readback "$MR_PY" -c '
import csv
import math
import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
from metalrocs import ColorForceField, ShapeQuery, ShapeSet, all_vs_all, knn, screen

work, evidence = map(Path, sys.argv[1:])
base_cols = [
    "rank", "score", "query_index", "shard_index", "shard_path", "conf_index",
    "mol_index", "conf_id", "name", "shape_tanimoto", "color_tanimoto", "tanimoto_combo",
]
clash_cols = [*base_cols, "clash_overlap"]

def read_csv(name):
    target = evidence / name
    with target.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)

hdr, rows = read_csv("rank-stdout.stdout")
assert hdr == base_cols
assert read_csv("hits.csv") == (base_cols, rows)
table = parquet.read_table(evidence / "hits.parquet")
assert table.column_names == base_cols and table.schema.field("score").type == pa.float64()
columnar = table.to_pylist()
assert len(rows) == len(columnar) == 2
for rank, (row, stored) in enumerate(zip(rows, columnar), start=1):
    assert int(row["rank"]) == stored["rank"] == rank
    assert row["name"] == stored["name"]
    assert float(row["score"]) == stored["score"] == float(row["tanimoto_combo"])
assert rows[0]["name"] == "matched-diol" and int(rows[0]["mol_index"]) == 1
assert math.isclose(float(rows[0]["shape_tanimoto"]), 1.0, abs_tol=1e-4)

s_hdr, sharded = read_csv("rank-shards.stdout")
assert s_hdr == base_cols and len(sharded) == 2
assert sharded[0]["name"] == "matched-diol" and sharded[0]["shard_index"] == "1"

query = ShapeSet.from_sdf(work / "query.sdf")
archive = work / "library.mrocs"
library = ShapeSet.load(archive, mmap=True)
shard_paths = sorted((work / "rank-shards").glob("part-*.mrocs"))
for database, expected_shard in ((library, 0), ([archive], 0), (shard_paths, 1)):
    hits = screen(query, database, top_k=2, transforms=True)
    assert [hit.name for hit in hits] == [row["name"] for row in rows]
    assert hits[0].shard_index == expected_shard and hits[0].transform.shape == (4, 4)
    assert hits[0].clash_overlap is None
    assert math.isclose(hits[0].score, float(rows[0]["score"]), abs_tol=1e-5)

rrf_hdr, rrf_rows = read_csv("rrf.csv")
assert rrf_hdr == base_cols and len(rrf_rows) == 3
assert [r["name"] for r in rrf_rows] == ["cyclohexane", "matched-diol", "propane"]
assert [int(r["shard_index"]) for r in rrf_rows] == [0, 1, 2]
assert math.isclose(float(rrf_rows[0]["score"]), float(rrf_rows[1]["score"]), rel_tol=1e-9)
assert float(rrf_rows[1]["score"]) > float(rrf_rows[2]["score"])
assert not math.isclose(float(rrf_rows[0]["score"]), float(rrf_rows[0]["tanimoto_combo"]), abs_tol=1e-3)
pc_hdr, pc_rows = read_csv("per-conf.csv")
assert pc_hdr == base_cols and len(pc_rows) == 4
assert sorted(int(r["conf_id"]) for r in pc_rows if r["name"] == "matched-diol") == [0, 1]

ff = ColorForceField.mills_dean()
q2 = ShapeSet.from_sdf(work / "queries2.sdf", force_field=ff, gaussian="exact")
exact_shards = sorted((work / "exact-shards").glob("part-*.mrocs"))
py_rrf = screen(
    q2, exact_shards, fusion="rrf", rrf_k=10, w_shape=2.0, w_color=0.5,
    starts="features", max_preiters=4, max_postiters=10,
)
assert [h.name for h in py_rrf] == [r["name"] for r in rrf_rows]
assert all(math.isclose(h.score, float(r["score"]), rel_tol=1e-6) for h, r in zip(py_rrf, rrf_rows))
weighted = screen(q2[0], exact_shards, top_k=1, w_shape=2.0, w_color=0.5)[0]
assert math.isclose(weighted.score, 2.0 * weighted.shape_tanimoto + 0.5 * weighted.color_tanimoto, rel_tol=1e-5)
assert not math.isclose(weighted.score, weighted.combo, abs_tol=1e-3)
assert len(screen(q2, exact_shards, fusion="mean", top_k=3)) == 3

cl_hdr, cl_rows = read_csv("clash.csv")
assert cl_hdr == clash_cols and len(cl_rows) == 2
cl_table = parquet.read_table(evidence / "clash.parquet")
assert cl_table.column_names == clash_cols and cl_table.schema.field("clash_overlap").type == pa.float64()
cl_parquet = cl_table.to_pylist()
assert cl_rows[0]["name"] == "matched-diol" and float(cl_rows[0]["clash_overlap"]) > 0.0
assert math.isclose(cl_parquet[0]["clash_overlap"], float(cl_rows[0]["clash_overlap"]), rel_tol=1e-6)
py_clash = screen(ShapeQuery.load(work / "query.sq"), exact_shards, top_k=2, opt_param=0.5, color_gradient=True, clash_weight=0.25)
assert math.isclose(py_clash[0].clash_overlap, float(cl_rows[0]["clash_overlap"]), rel_tol=1e-6)

dense = np.empty((3, 3), dtype=np.float32)
for q_slice, f_slice, block in all_vs_all(library, by="shape", block_size=2):
    dense[q_slice, f_slice] = block
np.testing.assert_allclose(np.diag(dense), 1.0, atol=1e-4)
knn_idx, knn_scores = [], []
for _, idx, vals in knn(library, 2, by="shape", block_size=2):
    knn_idx.append(idx)
    knn_scores.append(vals)
nbrs = np.concatenate(knn_idx, axis=0)
vals = np.concatenate(knn_scores, axis=0)
masked = dense.copy()
np.fill_diagonal(masked, -np.inf)
expected_idx = np.argsort(-masked, axis=1, kind="stable")[:, :2]
np.testing.assert_array_equal(nbrs, expected_idx)
np.testing.assert_allclose(vals, np.take_along_axis(masked, expected_idx, axis=1), atol=1e-6)
print("rank-readback ok: base, shards, auto-prep/RRF, weighted combo, .sq clash, all_vs_all/knn")
' "$MR_WORK" "$MR_EVIDENCE"
cat "$MR_EVIDENCE/rank-readback.stdout"
```

The top hit must be `matched-diol` across single-query stdout, CSV, Parquet, sharded (`rank-shards`), `.sq` clash, and Python `screen` runs. For the two-query `rrf` run (`queries2.sdf` containing `query-diol` and `cyclohexane` against `exact-shards`), `cyclohexane` and `matched-diol` tie at the top RRF score and deterministic shard order places `cyclohexane` (shard `0`) ahead of `matched-diol` (shard `1`), matching Python `screen(..., fusion="rrf")` identically; `--per-conformer` retains both `matched-diol` conformers (`conf_id` `0` and `1`), and `all_vs_all` and `knn` agree against the dense matrix.

## Gotchas

- `score` equals `tanimoto_combo` only for unweighted default `combo` ranking (`--w-shape 1 --w-color 1` with `--fusion max`, or with `--fusion mean` over a single query); weighted combos, other `--by` metrics, multi-query `--fusion mean`, and `--fusion rrf` (even with one query) change `score` while `tanimoto_combo` stays unweighted.
- `metalrocs screen` suppresses stdout CSV whenever `--csv`, `--parquet`, or `--sdf` is given (pass `--csv -` alongside other outputs if stdout CSV is still wanted).
- Molecule indices from distinct shards are independent (even interleaved indices *within* one shard reduce accurately, whereas split keys across separate shards rank separately).
- Supply an iterable for Python `screen` archive paths (e.g., `[path]`); a bare path (`str` or `os.PathLike`) raises `TypeError`.
