# Getting started

Use moloverlay on an Apple Silicon Mac with macOS 13 or later and Python 3.11 or later. A source install requires Git and the Xcode command line tools (Clang 19+ / Xcode 16.3+ for `#embed`). Create and activate a virtual environment, then install from the repository with the RDKit extra.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "moloverlay[rdkit] @ git+https://github.com/snaeppi/moloverlay.git"
```

Use the plain `moloverlay` requirement in that command if your inputs are already prepared as `.shapes` files. The core package uses NumPy and Metal. The RDKit extra is needed to read SDF files or RDKit molecules and to export aligned structures.

## Overlay two molecules

Generate one 3D conformer for each molecule with RDKit. Pack the conformers into `ShapeSet` objects, then overlay the probe onto the query.

```python
from rdkit import Chem
from rdkit.Chem import AllChem

from moloverlay import ShapeSet, apply_transform, device_name, overlay


def embed(smiles):
	mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
	conf_id = AllChem.EmbedMolecule(mol, randomSeed=42)
	if conf_id < 0:
		raise RuntimeError(f"Could not embed {smiles}")
	return mol, conf_id


query, query_id = embed("Oc1ccccc1")
probe, probe_id = embed("COc1ccccc1")
reference = ShapeSet.from_rdkit([query], conf_ids=[query_id])
database = ShapeSet.from_rdkit([probe], conf_ids=[probe_id])

scores = overlay(reference, database)
aligned = apply_transform(probe, scores.transform[0], conf_id=probe_id)
print(device_name())
print(float(scores.shape_tanimoto[0]), float(scores.color_tanimoto[0]))
```

The script prints the GPU name and two scores between 0 and 1. `scores.combo` adds the shape and color scores. `aligned` is an RDKit copy whose selected conformer lies in the query's coordinate system.

## Save the prepared library

Reuse the database for later queries without repeating RDKit preparation.

```python
database.save("library.shapes")
database = ShapeSet.load("library.shapes", mmap=True)
```

Try the [cookbook](cookbook.md) for SDF input, ranking, and export, or the [screening guide](screening.md) for CLI, sharded screening, and HTTP serving workflows. See the [coordinate convention](coordinates.md) for the returned transform.
