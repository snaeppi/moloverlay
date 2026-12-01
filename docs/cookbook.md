# Cookbook

These recipes assume you installed the RDKit extra and have files with 3D coordinates. Use `query.sdf` with a single query record and `library.sdf` with the conformers to screen. For the batch examples, use `queries.sdf` with one record per query.

## Screen an SDF library

Use `ShapeSet.from_sdf` to read `.sdf` or `.sdf.gz`. Each SDF record has its own molecule index unless you pass `group_by="_Name"` or an SD property name to keep consecutive or matching conformer records under one molecule index. Choose `scores_only=True` if you need just a ranking.

```python
from metalrocs import ShapeSet, overlay

query = ShapeSet.from_sdf("query.sdf")
database = ShapeSet.from_sdf("library.sdf")
scores = overlay(query, database, scores_only=True)

for row in scores.combo.argsort()[::-1][:10]:
	mol_index = int(database.mol_index[row])
	print(mol_index, database.molecule_names.get(mol_index), float(scores.combo[row]))
```

Reuse `database` for multiple calls or save it with `database.save("library.mrocs")`. If the input exceeds the memory available on your Mac, use `ShapeSet.iter_sdf` (or `metalrocs prepare --shard-size` with `--group-by`) to process batches cleanly. When streaming with `group_by`, consecutive conformer records sharing the same key are merged into one molecule; group a compound's conformers contiguously in the input SDF before streaming so they stay under one `mol_index` and inside the same shard. To reuse those batches, save each one to a separate `.mrocs` file and pass the paths to `overlay_shards`.

## Keep the best conformer per molecule

Supply one RDKit molecule object with multiple conformers for each compound. `best_per_molecule` groups by `database.mol_index`, so repeated SDF records are treated as distinct molecules even when they have the same name.

```python
from metalrocs import ShapeSet, overlay

# molecules is a sequence of RDKit Mol objects with one or more 3D conformers each.
query = ShapeSet.from_sdf("query.sdf")
database = ShapeSet.from_rdkit(molecules)
scores = overlay(query, database)
best = scores.best_per_molecule(database, by="combo", w_shape=1.0, w_color=0.5)

for row in best.weighted_combo(1.0, 0.5).argsort()[::-1][:10]:
	print(int(best.mol_index[row]), int(best.conf_id[row]), float(best.combo[row]))
```

The best conformer is selected by the requested weighted score. `best.combo` still gives the unweighted sum for that conformer. To rank by a Tversky variant, use `by="ref_tversky_combo"` or `by="fit_tversky_combo"`. `best.conf_index` gives the selected row of the original `ShapeSet`.

## Batch queries against one database

```python
from metalrocs import ShapeSet, overlay_batch

queries = ShapeSet.from_sdf("queries.sdf")
database = ShapeSet.from_sdf("library.sdf")
scores = overlay_batch(queries, database, opt_param=0.5, scores_only=True)
best = scores.best_per_molecule(database)
top_rows = best.combo.argsort(axis=1)[:, ::-1][:, :10]
print(best.mol_index[top_rows])
```

Score arrays have shape `(Q, N)`, with queries on the first axis. The reduced arrays have shape `(Q, M)`, with one column per molecule. `opt_param=0.5` gives shape and color equal weight during pose search. Each query has its own ranking.

## Score poses already in the query coordinate system

Use `score` for existing docking poses that share the query's coordinate system. Use `score_batch` to repeat the comparison for multiple queries.

```python
from metalrocs import ShapeSet, score

query = ShapeSet.from_sdf("query.sdf")
poses = ShapeSet.from_sdf("docked.sdf")
scores = score(query, poses, scores_only=True)
print(scores.shape_tanimoto, scores.color_tanimoto)
```

The values describe the input poses. Use `overlay` when you want a new alignment.

## Refine a pose or align a fragment

To refine docking poses in the query's coordinate system, use `starts="current"`.

```python
from metalrocs import ShapeSet, overlay

query = ShapeSet.from_sdf("query.sdf")
docked = ShapeSet.from_sdf("docked.sdf")
refined = overlay(query, docked, starts="current", max_preiters=5, max_postiters=15)
```

For an external alignment, pass its fit-to-query matrix as `initial_poses`. Pass a shared `(S, 4, 4)` stack to try several starts, or `(N, S, 4, 4)` to supply different starts per fit. For `overlay_batch`, use `(Q, N, S, 4, 4)` for per-pair starts. Set both iteration limits to zero to choose among the starts without refinement.

For a fragment library, use `starts="atoms"` to also place each fit's center at the query atoms. Use `"features"` or `"rings"` to seed at pharmacophore centers or at centers of the `ring` feature type. Each mode also tries the standard inertial starts.

## Use a different color force field

Prepare the query and library with the same force field. The Mills-Dean-style preset includes hydrophobes, aromatic ring centers, and selected cross-type interactions.

```python
from metalrocs import ColorForceField, ShapeSet, overlay

field = ColorForceField.mills_dean()
query = ShapeSet.from_sdf("query.sdf", force_field=field)
database = ShapeSet.from_sdf("library.sdf", force_field=field)
scores = overlay(query, database, opt_param=0.5)
```

For your own field, pass a mapping of type names to SMARTS. Each match places a feature at the mean of its atoms. Pass per-type `radii` in ångströms and a symmetric `interactions` matrix in the mapping's insertion order. Use `field.type_id(name)` when supplying numeric types to `ShapeSet.from_arrays`, and use `field.save("field.json")` and `ColorForceField.load("field.json")` (or `to_json` and `from_json`) to serialize custom fields as JSON. To tune individual points, pass `feature_weights` or `feature_radii` to `from_arrays`.

To use RDKit's `atomSubset`, `notColorAtoms`, `customFeatures`, or `atomRadii`, pass a `ShapeInputOptions` object as `shape_options` to `ShapeSet.from_rdkit`. You can also pass one options object per molecule. Custom feature positions are in the conformer's input coordinate system. RDKit's fixed-pose `ScoreMol` shifts custom feature positions by the selected atoms' centroid, so its color scores can differ. For full-molecule SDF export after fitting on an atom subset, apply the returned transform to the original molecule with `apply_transform`.

Pass `gaussian="exact"` when preparing both query and library to use the exact exponential and the full distance range for shape and color. Saved libraries retain their Gaussian mode and force field.

## Build a consensus query and score pocket clashes

Prepare each ligand in the same crystal coordinate system. Pass one conformer per ligand to `ShapeQuery.from_consensus`. Each ligand contributes its weighted share of the shape and pharmacophore density.

```python
from metalrocs import ShapeQuery, ShapeSet, overlay

query = ShapeQuery.from_consensus(
	[ShapeSet.from_sdf("ligand-a.sdf"), ShapeSet.from_sdf("ligand-b.sdf")],
	weights=[2, 1],
)
query.save("consensus.sq")
query = ShapeQuery.load("consensus.sq")
database = ShapeSet.from_sdf("library.sdf")
scores = overlay(query, database)
```

Wrap a single conformer with `ShapeQuery(shape)` to edit its pharmacophore. `with_feature_weight(index, weight)` returns an edited query. Use zero to disable a feature. `add_feature(position, "donor", weight=2.0)` adds a feature at an input-frame position.

Pass receptor atom coordinates and radii in that same frame to `query.with_exclusions(pocket_coords, pocket_radii)`, or pass an RDKit receptor molecule to `query.with_receptor(receptor, cutoff=6.0)` to extract heavy atoms within the cutoff distance. Both `score` and `overlay` report the positive overlap as `scores.clash_overlap`. To penalize clashes while searching, pass `clash_weight` to `overlay`. The returned shape and color similarities describe the pose the search selected. The clash overlap is also available in `best_per_molecule` and the exported SDF.

## Rescore an aligned pose by electrostatics

Supply each molecule's input coordinates and partial charges in the same atom order. Include explicitly charged hydrogens. Use the same charge assignment method for both molecules.

```python
from metalrocs import electrostatic_score

# These arrays describe the query and database conformer at row k.
esp = electrostatic_score(
	query_xyz, query_charges, fit_xyz, fit_charges,
	transform=scores.transform[k],
)
print(float(esp[0]))
```

Omit `transform` if both poses already share a coordinate system. For multiple fits, concatenate their atom rows and pass `fit_offsets` plus their `(N, 4, 4)` transforms. You can also call `electrostatic_score_rdkit(query_mol, fit_mols, charges="gasteiger", transform=scores.transform)` to compute Gasteiger or MMFF94 partial charges with explicit hydrogens on copies of RDKit molecules, or pass `charge_prop` to read precomputed atomic charges. The returned array contains one signed ESP Tanimoto per fit. The score uses the ESP-Sim Gaussian approximation. [ESP-Sim](https://github.com/hesther/espsim)

## Export aligned hits with scores

Keep the source RDKit molecules so the writer can export the selected conformers. Read and pack the molecules in the same order. This example raises on an invalid input record.

```python
from rdkit import Chem
from metalrocs import ShapeSet, overlay, write_aligned_sdf

query = ShapeSet.from_sdf("query.sdf")
molecules = list(Chem.SDMolSupplier("library.sdf", removeHs=False))
if any(mol is None for mol in molecules):
	raise ValueError("library.sdf contains an invalid record")

database = ShapeSet.from_rdkit(molecules)
scores = overlay(query, database)
best = scores.best_per_molecule(database)
top = best.combo.argsort()[::-1][:10]
write_aligned_sdf("hits.sdf", molecules, database, best, indices=top)
```

The output records include the aligned coordinates and SDF properties such as `shape_tanimoto`, `color_tanimoto`, and `tanimoto_combo`. The writer needs transforms. For batched scores, pass `query_index` to select the query.

## View the top hit in a notebook

Install `py3Dmol` in the notebook environment with `%pip install py3Dmol`. Run the export recipe first, then compare its first hit with the original query.

```python
import py3Dmol
from rdkit import Chem

query = next(iter(Chem.SDMolSupplier("query.sdf", removeHs=False)))
hit = next(iter(Chem.SDMolSupplier("hits.sdf", removeHs=False)))

view = py3Dmol.view(width=640, height=420)
view.addModel(Chem.MolToMolBlock(query), "sdf")
view.addModel(Chem.MolToMolBlock(hit), "sdf")
view.setStyle({"model": 0}, {"stick": {"color": "#468bdb"}})
view.setStyle({"model": 1}, {"sphere": {"color": "#df7235", "scale": 0.24}})
view.zoomTo()
view.show()
```
