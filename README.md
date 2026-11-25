<img src="assets/icon.svg" width="64" height="64" alt="">

# metal-rocs

metal-rocs overlays molecular shapes on the Apple Silicon GPU, in the style of OpenEye FastROCS, and you call it from Python. It runs the shape search of RDKit `rdShapeAlign`, so its scores match RDKit's, and it runs that search for a whole conformer database at once.

On an M4 Pro, metal-rocs runs 329,000 shape overlays per second, 10 times as fast as RDKit on all 12 CPU cores. 99.99% of the 44,970 pairs it scores land within 0.02 of RDKit's shape Tanimoto. The [benchmark report](benchmarks/results/2026-11-25-m4pro.md) has the runs, the error counts, and what limits the GPU.

metal-rocs scores shape only. Color features come next. See the [roadmap](docs/design.md#roadmap).

## Overlay a query on a database

```python
from rdkit import Chem
from rdkit.Chem import AllChem

from metalrocs import ShapeSet, overlay


def embed(smiles, n_confs):
	mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
	AllChem.EmbedMultipleConfs(mol, n_confs, randomSeed=42)
	return mol


query = ShapeSet.from_rdkit([embed("CC(=O)Nc1ccc(O)cc1", 1)], conf_ids=[0])
database = ShapeSet.from_rdkit([embed(s, 10) for s in ["CC(=O)Oc1ccccc1C(=O)O", "OCc1ccc(O)cc1", "CCCCCCCC"]])

scores = overlay(query, database)
for k in scores.shape_tanimoto.argsort()[::-1][:3]:
	print(database.mol_index[k], database.conf_id[k], scores.shape_tanimoto[k])
```

`ShapeSet.from_rdkit` reads the heavy atoms of every conformer and keeps them on the GPU. `overlay` returns one row per database conformer, with its best `shape_tanimoto`, its `overlap`, and the `transform` that moves it onto the query. `score` scores each conformer where it sits, as RDKit `ScoreMol` does.

[The design note](docs/design.md) explains the scoring model, the search, and how the work maps onto the GPU.

## Development

metal-rocs needs macOS on Apple Silicon, [uv](https://docs.astral.sh/uv/), and the Xcode command line tools. Run the tests from the repository root:

```sh
uv run pytest
```

`uv run` rebuilds the extension first when a file under `src/metalrocs/` that ends in `.mm` or `.metal` has changed, or when `pyproject.toml` or `CMakeLists.txt` has changed. The `cache-keys` list in `pyproject.toml` sets which files trigger the rebuild.

Run the benchmark against RDKit:

```sh
uv run python benchmarks/run.py
```

It takes about 4 minutes on an M4 Pro and writes `benchmarks/results/<date>-<chip>.json` and `.md`. The tests and the benchmark need a real GPU, so they run locally, not on hosted CI.

metal-rocs is MIT licensed. It ports the search from NCBI [pubchem-align3d](https://github.com/ncbi/pubchem-align3d), which is public domain. The atom radius table comes from RDKit `External/pubchem_shape/PubChemShape.cpp`, which is BSD-3 licensed.
