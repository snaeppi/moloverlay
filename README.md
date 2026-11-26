<img src="assets/icon.svg" width="64" height="64" alt="">

# metal-rocs

metal-rocs overlays molecular shapes on the Apple Silicon GPU, in the style of OpenEye FastROCS, and you call it from Python. It runs the search of RDKit `rdShapeAlign` with its default options, color features included, so its shape and color scores match RDKit's, and it runs that search for a whole conformer database at once.

On an M4 Pro, metal-rocs runs 427,000 overlays per second with color features, 15.9 times as fast as RDKit on all 12 CPU cores. Of the 44,970 pairs it scores, all but one land within 0.02 of RDKit's shape Tanimoto and 99.98% within 0.02 of its color Tanimoto. The [benchmark report](benchmarks/results/2026-11-26-m4pro.md) has the runs, the error counts, and what limits the GPU. On five complete DUD-E diverse targets (40,534 molecules, 405,285 conformers), TanimotoCombo ROC-AUC matches RDKit within 0.00049 and EF1% is identical across all five targets. See the [enrichment report](benchmarks/results/2026-11-26-dude-enrichment.md).

The search climbs the shape overlap and scores color at the best shape pose, as RDKit does with `opt_param = 1.0`, its default. metal-rocs does not optimize color during the search. See the [roadmap](docs/design.md#roadmap).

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
combo = scores.shape_tanimoto + scores.color_tanimoto
for k in combo.argsort()[::-1][:3]:
	print(database.mol_index[k], database.conf_id[k], scores.shape_tanimoto[k], scores.color_tanimoto[k])
```

`ShapeSet.from_rdkit` reads the heavy atoms and color features of every conformer and keeps them on the GPU. Pass `color=False` to read atoms only. `overlay` takes a single-conformer query and returns one row per database conformer, with its best `shape_tanimoto`, the `color_tanimoto` at that pose, its `overlap`, and the `transform` that moves it onto the query. Their sum is the TanimotoCombo score of FastROCS. `overlay_batch` overlays a multi-conformer query `ShapeSet` in one GPU dispatch and returns `(Q, N)` arrays. `score` and `score_batch` score conformers where they sit, as RDKit `ScoreMol` does.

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

It takes about 4 minutes on an M4 Pro and writes `benchmarks/results/<date>-<chip>.json` and `.md`, adding `-2`, `-3`, and so on to the name when those files exist. The tests and the benchmark need a real GPU, so they run locally, not on hosted CI.

Compare virtual screening enrichment against RDKit on DUD-E diverse targets:

```sh
uv run python benchmarks/enrichment.py
```

### Wheels

Build and verify `macosx_13_0_arm64` wheels for Python 3.11 to 3.14 and the source distribution into `dist/`:

```sh
./scripts/build-wheels.sh
```

Pass specific Python versions as arguments to build a subset, such as `./scripts/build-wheels.sh 3.13`. The script checks archive contents and `otool -L` dependencies, rebuilds a wheel from the source distribution, and tests each wheel in fresh virtual environments with and without RDKit.

metal-rocs is MIT licensed. It ports the search from NCBI [pubchem-align3d](https://github.com/ncbi/pubchem-align3d), which is public domain. The atom radius table comes from RDKit `External/pubchem_shape/PubChemShape.cpp`, which is BSD-3 licensed.
