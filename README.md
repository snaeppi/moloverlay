<img src="assets/icon.svg" width="64" height="64" alt="">

# metal-rocs

metal-rocs overlays molecular shapes on the Apple Silicon GPU, in the style of OpenEye FastROCS, and you call it from Python. It runs the search of RDKit `rdShapeAlign` with its default options, color features included, so its shape and color scores match RDKit's, and it runs that search for a whole conformer database at once.

On an M4 Pro, metal-rocs runs 486,000 overlays per second with color features, 18.7 times as fast as RDKit on all 12 CPU cores. Of the 44,970 pairs it scores, all but one land within 0.02 of RDKit's shape Tanimoto and 99.98% within 0.02 of its color Tanimoto. The [benchmark report](benchmarks/results/2026-11-29-m4pro.md) has the runs, error counts, and GPU timings. On all eight DUD-E diverse targets (112,772 molecules, 1,127,568 conformers), TanimotoCombo ROC-AUC matches RDKit within 0.00055, and EF1% is identical across all eight. See the [enrichment report](benchmarks/results/2026-11-29-track-d-dude-enrichment.md).

The search supports `opt_param` across `[0.0, 1.0]` (default `1.0`, pure shape), ranking start poses, pruning Cycle 0, and selecting Cycle 1 winners using `opt_param * shape_tanimoto + (1 - opt_param) * color_tanimoto`, matching RDKit `AlignShapes`. See the [roadmap](docs/roadmap.md).

## Overlay a query on a database

```python
from rdkit import Chem
from rdkit.Chem import AllChem

from metalrocs import ShapeSet, overlay, write_aligned_sdf


def embed(smiles, n_confs):
	mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
	AllChem.EmbedMultipleConfs(mol, n_confs, randomSeed=42)
	return mol


query = ShapeSet.from_rdkit([embed("CC(=O)Nc1ccc(O)cc1", 1)], conf_ids=[0])
molecules = [embed(s, 10) for s in ["CC(=O)Oc1ccccc1C(=O)O", "OCc1ccc(O)cc1", "CCCCCCCC"]]
database = ShapeSet.from_rdkit(molecules)

scores = overlay(query, database)
best = scores.best_per_molecule(database)
top = best.combo.argsort()[::-1][:3]
for idx in top:
	print(best.mol_index[idx], best.conf_id[idx], best.shape_tanimoto[idx], best.color_tanimoto[idx])
write_aligned_sdf("hits.sdf", molecules, database, best, indices=top)
```

`ShapeSet` packs heavy atoms and color features once and keeps conformers resident on the GPU. Save a prepared library with `database.save("library.mrocs")` and reload it without RDKit using `ShapeSet.load("library.mrocs", mmap=True)`. The file preserves molecule names from RDKit and SDF input alongside conformer IDs.

`overlay` returns shape and color Tanimoto, raw overlaps, Tversky variants, ScaledColor, and a transform for each database conformer. Use `weighted_combo(w_shape, w_color)` to weight the Tanimoto scores, or pass the weights to `best_per_molecule` to rank conformers. `overlay_batch` takes multiple queries in one GPU dispatch. `score` and `score_batch` evaluate conformers at their input coordinates. Pass `scores_only=True` to omit transforms.

Use `overlay_shards(queries, paths, scores_only=True)` to screen a library split across `.mrocs` archives. It yields each `(ShapeSet, Scores)` pair in input order and loads the next archive while Metal searches the current shard. Discard each result after processing it to keep only a few shards in memory.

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
