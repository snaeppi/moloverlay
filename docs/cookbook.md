# Cookbook

These recipes assume you installed the RDKit extra and have files with 3D coordinates. Use `query.sdf` with a single query record and `library.sdf` with the conformers to screen. For the batch examples, use `queries.sdf` with one record per query.

## Screen an SDF library

Use `ShapeSet.from_sdf` to read `.sdf` or `.sdf.gz`. Each SDF record has its own molecule index. Choose `scores_only=True` if you need just a ranking.

```python
from metalrocs import ShapeSet, overlay

query = ShapeSet.from_sdf("query.sdf")
database = ShapeSet.from_sdf("library.sdf")
scores = overlay(query, database, scores_only=True)

for row in scores.combo.argsort()[::-1][:10]:
	mol_index = int(database.mol_index[row])
	print(mol_index, database.molecule_names.get(mol_index), float(scores.combo[row]))
```

Reuse `database` for multiple calls or save it with `database.save("library.mrocs")`. If the input exceeds the memory available on your Mac, use `ShapeSet.iter_sdf` to process batches. To reuse those batches, save each one to a separate `.mrocs` file and pass the paths to `overlay_shards`.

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
view.addModel(Chem.MolToMolBlock(query), "mol")
view.addModel(Chem.MolToMolBlock(hit), "mol")
view.setStyle({"model": 0}, {"stick": {"color": "#468bdb"}})
view.setStyle({"model": 1}, {"stick": {"color": "#df7235"}})
view.zoomTo()
view.show()
```
