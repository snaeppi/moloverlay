# Prepare a conformer library

Prepare an archive once so subsequent screens can reuse the packed conformers. Large libraries can be prepared as ordered shards.

## Sub-features

- `prepare-sdf` creates a single archive from SDF.
- `prepare-shards` prepares a gzipped SDF as multiple archives.
- `prepare-cxsmiles` prepares a record with 3D CXSMILES coordinates.
- `prepare-python` builds a `ShapeSet` from SDF or RDKit molecules and saves it for later use.

## How to get to it (user POV)

- In a terminal, run `metalrocs prepare INPUT OUTPUT`. Add `--shard-size` and give a new directory as `OUTPUT` to create shards.
- In Python, call `ShapeSet.from_sdf` or `ShapeSet.from_rdkit`, then `save` and `ShapeSet.load`.

## Driving it with the CLI and Python

Use the Launch fixture. `launch-prepare` already records the single SDF command and Doctor opens its archive. Prepare the other formats and read back the archive contents in a separate invocation.

```bash
gzip -c "$MR_WORK/library.sdf" > "$MR_WORK/library.sdf.gz"
printf '%s\n' 'CCC |(0,0,0;1.5,0,0;2,1,0.5)| propane' > "$MR_EVIDENCE/propane.cxsmiles"
record prepare-shards "$MR_CLI" prepare "$MR_WORK/library.sdf.gz" "$MR_WORK/gzip-shards" --shard-size 1
record prepare-cxsmiles "$MR_CLI" prepare "$MR_EVIDENCE/propane.cxsmiles" "$MR_WORK/propane.mrocs"
record prepare-archives "$MR_PY" -c '
import sys
from pathlib import Path
from rdkit import Chem
from metalrocs import ShapeSet

work = Path(sys.argv[1])
expected = ["cyclohexane", "matched-diol", "propane"]

def names(shapes):
    return [shapes.molecule_names[int(index)] for index in shapes.mol_index]

source = work / "library.sdf"
from_sdf = ShapeSet.from_sdf(source)
from_rdkit = ShapeSet.from_rdkit(list(Chem.SDMolSupplier(str(source), removeHs=False)))
for label, shapes in (("python-sdf", from_sdf), ("python-rdkit", from_rdkit)):
    path = work / f"{label}.mrocs"
    shapes.save(path)
    assert names(ShapeSet.load(path, mmap=True)) == expected
    print(path.name, expected)

single = names(ShapeSet.load(work / "library.mrocs", mmap=True))
assert single == expected, single
print("library.mrocs", single)
parts = sorted((work / "gzip-shards").glob("part-*.mrocs"))
assert len(parts) == 3, parts
for part, name in zip(parts, expected):
    loaded = ShapeSet.load(part, mmap=True)
    assert len(loaded) == 1 and names(loaded) == [name], part
    print(part.name, name)
assert names(ShapeSet.load(work / "propane.mrocs", mmap=True)) == ["propane"]
print("propane.mrocs", ["propane"])
' "$MR_WORK"
```

`prepare-archives.stdout` proves that the single and Python archives have the expected record order, each shard can be reopened, and the CXSMILES name survives packing.

## Gotchas

- CXSMILES needs embedded 3D coordinates. A plain SMILES string is insufficient.
- Shard output needs a new directory. Use a fresh output path on reruns.
- Compare archive names via `mol_index` because shards can retain source record indices.
