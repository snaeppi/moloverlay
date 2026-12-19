# Prepare a conformer library

Prepare an archive once so subsequent screens can reuse the packed conformers. Large libraries can be prepared as ordered shards, grouped by compound, and parameterized with custom color force fields or exact Gaussians.

## Sub-features

- `prepare-sdf` creates a single `.mrocs` archive from SDF (uncompressed regular SDF and CXSMILES inputs, single or sharded, embed `0x80000010`/`0x80000011` source spans and fingerprint metadata; SDF inputs also embed `0x80000013` `source_id`).
- `prepare-shards` writes ordered `part-*.mrocs` shards from SDF, `.sdf.gz`, or 3D CXSMILES.
- `prepare-cxsmiles` prepares 3D CXSMILES (`.smi`, `.smiles`, `.cxsmiles`, and `.gz` variants).
- `prepare-grouped` groups conformers into one `mol_index` via `--group-by _Name` or an SD property (single-archive `prepare` and `from_sdf` allow interleaved records; `--shard-size` / `iter_sdf` require consecutive retained records and reject nonconsecutive repeats).
- `prepare-forcefield` selects `--force-field` (`mills-dean` or JSON path), `--gaussian exact`, `--shape-only`, `--workers`, and `--skip-invalid`.
- `prepare-python` builds `ShapeSet` (`from_sdf`, `iter_sdf`, `from_rdkit`, `iter_rdkit`, `from_arrays`, `concat`) and persists binary `.mrocs`, legacy `.npz` (`mmap=False`), or `ShapeQuery` `.sq` archives.

## How to get to it (user POV)

- In a terminal, run `metalrocs prepare INPUT OUTPUT`. Pass `--shard-size N` to a non-existing `OUTPUT` directory for shards, `--group-by _Name` (or a property name) for multi-conformer SDF grouping, `--force-field mills-dean` or a JSON file, `--gaussian exact`, `--shape-only`, `--workers N`, or `--skip-invalid`.
- In Python, call `ShapeSet.from_sdf`, `ShapeSet.iter_sdf`, `ShapeSet.from_rdkit`, `ShapeSet.iter_rdkit`, or `ShapeSet.from_arrays`, combine compatible sets with `ShapeSet.concat`, and round-trip libraries via `ShapeSet.save` and `ShapeSet.load` (and single-conformer queries via `ShapeQuery.save` and `ShapeQuery.load` for `.sq` archives).

## Driving it with the CLI and Python

Use the Launch fixture (`launch-prepare` already writes `$MR_WORK/library.mrocs` checked by Doctor). Prepare the additional formats, grouped archives, and error guards, then reopen and verify every output.

```bash
record prepare-fixtures "$MR_PY" -c '
import gzip
import sys
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem
from metalrocs import ColorForceField

work, evidence = map(Path, sys.argv[1:])
cyc, diol, _ = list(Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False))
diol_c1 = Chem.Mol(diol)
conf = diol_c1.GetConformer()
for idx, (x, y, z) in enumerate(conf.GetPositions()):
    conf.SetAtomPosition(idx, (x + 3.0, y + 4.0, z - 1.0))

(work / "library.sdf.gz").write_bytes(gzip.compress((work / "library.sdf").read_bytes()))
cx = "# 3D CXSMILES fixture\nCCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\n"
(evidence / "propane.cxsmiles").write_text(cx, encoding="utf-8")
(work / "propane.cxsmiles.gz").write_bytes(gzip.compress(cx.encode("utf-8")))

with Chem.SDWriter(str(work / "grouped-contig.sdf")) as writer:
    for mol, sid in ((cyc, "G0"), (diol, "G1"), (diol_c1, "G1")):
        rec = Chem.Mol(mol)
        rec.SetProp("series_id", sid)
        writer.write(rec)

bad_2d = Chem.MolFromSmiles("CCO")
AllChem.Compute2DCoords(bad_2d)
bad_2d.SetProp("_Name", "bad-2d")
with Chem.SDWriter(str(work / "grouped-interleaved.sdf")) as writer:
    for rec in (diol, cyc, bad_2d, diol_c1):
        writer.write(rec)

ColorForceField.mills_dean().save(evidence / "custom-ff.json")
' "$MR_WORK" "$MR_EVIDENCE"

record prepare-shards "$MR_CLI" prepare "$MR_WORK/library.sdf.gz" "$MR_WORK/gzip-shards" --shard-size 1
record prepare-cxsmiles "$MR_CLI" prepare "$MR_EVIDENCE/propane.cxsmiles" "$MR_WORK/propane.mrocs"
record prepare-cxsmiles-gz "$MR_CLI" prepare "$MR_WORK/propane.cxsmiles.gz" "$MR_WORK/propane-gz.mrocs"
record prepare-grouped-single "$MR_CLI" prepare "$MR_WORK/grouped-interleaved.sdf" "$MR_WORK/grouped-single.mrocs" \
  --group-by _Name --skip-invalid --workers 2
record prepare-grouped-shards "$MR_CLI" prepare "$MR_WORK/grouped-contig.sdf" "$MR_WORK/grouped-shards" \
  --shard-size 1 --group-by series_id --force-field "$MR_EVIDENCE/custom-ff.json" --gaussian exact
record prepare-mills-dean "$MR_CLI" prepare "$MR_WORK/library.sdf" "$MR_WORK/mills.mrocs" --force-field mills-dean
record prepare-shape-only "$MR_CLI" prepare "$MR_WORK/library.sdf" "$MR_WORK/shape-only.mrocs" --shape-only

if record prepare-bad-noncontig "$MR_CLI" prepare "$MR_WORK/grouped-interleaved.sdf" "$MR_WORK/bad-shards" \
  --shard-size 1 --group-by _Name --skip-invalid; then
  exit 1
fi
test "$(cat "$MR_EVIDENCE/prepare-bad-noncontig.exit")" -eq 2
test ! -e "$MR_WORK/bad-shards"
if record prepare-bad-flags "$MR_CLI" prepare "$MR_WORK/library.sdf" "$MR_WORK/bad-flags.mrocs" \
  --shape-only --force-field mills-dean; then
  exit 1
fi
test "$(cat "$MR_EVIDENCE/prepare-bad-flags.exit")" -eq 2
if record prepare-bad-cx-group "$MR_CLI" prepare "$MR_EVIDENCE/propane.cxsmiles" "$MR_WORK/bad-cx.mrocs" \
  --group-by _Name; then
  exit 1
fi
test "$(cat "$MR_EVIDENCE/prepare-bad-cx-group.exit")" -eq 2

record prepare-archives "$MR_PY" -c '
import struct
import sys
from pathlib import Path
import numpy as np
from rdkit import Chem
from metalrocs import ColorForceField, ShapeQuery, ShapeSet, score, write_aligned_sdf

work, evidence = map(Path, sys.argv[1:])
expected = ["cyclohexane", "matched-diol", "propane"]
names = lambda shapes: [shapes.molecule_names.get(int(index)) for index in shapes.mol_index]

with (work / "library.mrocs").open("rb") as f:
    magic, version, count = struct.unpack("<8sII", f.read(16))
    assert magic == b"MROCSBIN" and version == 1
    kinds = {struct.unpack("<IIQQ", f.read(24))[0] for _ in range(count)}
assert {0x80000010, 0x80000011, 0x80000013} <= kinds

assert names(ShapeSet.load(work / "library.mrocs", mmap=True)) == expected
parts = sorted((work / "gzip-shards").glob("part-*.mrocs"))
assert len(parts) == 3
for part, name in zip(parts, expected):
    loaded = ShapeSet.load(part, mmap=True)
    assert len(loaded) == 1 and names(loaded) == [name]
for cx_file in ("propane.mrocs", "propane-gz.mrocs"):
    assert names(ShapeSet.load(work / cx_file, mmap=True)) == ["propane"]

source = work / "library.sdf"
mols = list(Chem.SDMolSupplier(str(source), removeHs=False))
for label, shapes in (
    ("from-sdf", ShapeSet.from_sdf(source)),
    ("iter-sdf", ShapeSet.concat(list(ShapeSet.iter_sdf(source, batch_size=2)), reindex_molecules=False)),
    ("from-rdkit", ShapeSet.from_rdkit(mols)),
    ("iter-rdkit", ShapeSet.concat(list(ShapeSet.iter_rdkit(mols, batch_size=2)), reindex_molecules=False)),
):
    mrocs_path, npz_path = work / f"{label}.mrocs", work / f"{label}.npz"
    shapes.save(mrocs_path)
    shapes.save(npz_path)
    assert names(ShapeSet.load(mrocs_path, mmap=True)) == expected
    assert names(ShapeSet.load(npz_path, mmap=False)) == expected
    try:
        ShapeSet.load(npz_path, mmap=True)
    except ValueError:
        pass
    else:
        raise AssertionError("expected mmap=True failure on legacy .npz")

raw_set = ShapeSet.from_arrays(
    mols[2].GetConformer().GetPositions(), [1.7, 1.7, 1.7], molecule_names={0: "propane"}
)
assert names(raw_set) == ["propane"]

ff = ColorForceField.load(evidence / "custom-ff.json")
assert ff == ColorForceField.mills_dean()
mills = ShapeSet.load(work / "mills.mrocs", mmap=True)
assert mills.force_field == ff and len(mills.features) > len(ShapeSet.load(work / "library.mrocs").features)
shape_only = ShapeSet.load(work / "shape-only.mrocs", mmap=True)
assert len(shape_only.features) == 0 and np.all(shape_only.self_color == 0)

grouped_single = ShapeSet.load(work / "grouped-single.mrocs", mmap=True)
assert grouped_single.mol_index.tolist() == [0, 1, 0] and grouped_single.conf_id.tolist() == [0, 0, 1]
grouped_single.save(work / "grouped-single.npz")
assert ShapeSet.load(work / "grouped-single.npz", mmap=False).conf_id.tolist() == [0, 0, 1]

grouped_parts = sorted((work / "grouped-shards").glob("part-*.mrocs"))
assert len(grouped_parts) == 2
s0, s1 = (ShapeSet.load(p, mmap=True) for p in grouped_parts)
assert s0.force_field == ff and s0.gaussian == "exact"
assert s1.mol_index.tolist() == [1, 1] and s1.conf_id.tolist() == [0, 1]
joined = ShapeSet.concat([s0, s1], reindex_molecules=False)
contig_mols = list(Chem.SDMolSupplier(str(work / "grouped-contig.sdf"), removeHs=False))
write_aligned_sdf(work / "grouped-check.sdf", contig_mols, joined, score(s1[:1], joined), indices=[2])
[reopened_hit] = list(Chem.SDMolSupplier(str(work / "grouped-check.sdf"), removeHs=False))
assert reopened_hit.GetIntProp("mol_index") == 1 and reopened_hit.GetIntProp("conf_id") == 1

mixed = ShapeSet.concat([grouped_single, ShapeSet.from_sdf(work / "grouped-contig.sdf", group_by="series_id")])
try:
    write_aligned_sdf(work / "mixed-fail.sdf", contig_mols, mixed, score(grouped_single[:1], mixed))
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError exporting cross-source grouped concat")

sq_path = work / "prepare-query.sq"
ShapeQuery(ShapeSet.from_sdf(work / "query.sdf")).save(sq_path)
try:
    ShapeSet.load(sq_path)
except ValueError:
    pass
else:
    raise AssertionError("ShapeSet.load must reject .sq archives")
assert len(ShapeQuery.load(sq_path, mmap=True).shape) == 1
print("prepare-archives ok: sdf/gz/cxsmiles, shards, group-by, force-field, gaussian=exact, npz, sq")
' "$MR_WORK" "$MR_EVIDENCE"
cat "$MR_EVIDENCE/prepare-archives.stdout"
```

`prepare-archives.stdout` and the exit checks confirm single-file, gzipped, CXSMILES, grouped, force-field, `.npz`, and `.sq` archives round-trip cleanly while unsupported flag combinations exit `2`.

## Gotchas

- CXSMILES requires embedded 3D coordinates and does not support `--group-by`.
- Shard output requires a new directory (`metalrocs prepare` also rejects `input == output` and `--shape-only` with `--force-field`).
- With `--group-by`, `mol_index` identifies the molecule (shared across its conformers) while per-conformer flat source indices are stored in `_record_index` (section `18` in `.mrocs` and the `record_index` key in `.npz`). Streaming `--shard-size` keeps each group whole in one shard and rejects nonconsecutive repeats atomically; same-source `ShapeSet.concat` preserves `_record_index` across matching source identities (section `0x80000013` in `.mrocs` and the `source_id` key in `.npz`) whereas cross-source grouped concatenation clears `_record_index` to `-1`.
- Legacy `.npz` archives reject `mmap=True`; use `mmap=False` or `--no-mmap`. Archive validation also rejects buffers exceeding Metal `maxBufferLength` and non-positive `self_overlap`.
