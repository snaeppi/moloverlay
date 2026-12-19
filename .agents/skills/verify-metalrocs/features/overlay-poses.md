# Overlay and score poses

Python callers can measure similarity in the input coordinate system or search for alignments across custom starts, weights, and sharded archives, then apply fit-to-query transforms to RDKit conformers.

## Sub-features

- `pose-score` measures the input pose (`score` and `score_batch`, returning identity transforms unless `scores_only=True`).
- `pose-overlay` aligns probes via `overlay` and `overlay_batch` across `opt_param`, `color_gradient`, `max_preiters`/`max_postiters`, `starts` (`"inertial"`, `"current"`, `"atoms"`, `"features"`, `"rings"`), `initial_poses`, and extended metrics (`weighted_combo`, Tversky, `scaled_color`, `best_per_molecule` -> `MoleculeScores`).
- `pose-shards` streams `(ShapeSet, Scores)` per archive via `overlay_shards` with double-buffered GPU execution.
- `pose-transform` moves a conformer into the query frame via `apply_transform` (copying by default or updating in place with `copy=False`).

For `ShapeQuery` construction/editing, receptor exclusions, `ColorForceField` presets/JSON, `gaussian="exact"`, and electrostatic rescoring, run [custom-queries-and-scoring](custom-queries-and-scoring.md).

## How to get to it (user POV)

- Import `score` or `score_batch` from `metalrocs` to evaluate existing poses.
- Import `overlay`, `overlay_batch`, or `overlay_shards` to search and rank poses, reduce with `scores.best_per_molecule(...)`, and apply matrices with `apply_transform`.

## Driving it with Python

Use the baseline query SDF and library archive. Check fixed-pose scores (with and without `scores_only=True`), fitted alignments, search starts, `overlay_shards`, extended `Scores`/`MoleculeScores` properties, and both copy and in-place `apply_transform`.

```bash
record pose-python "$MR_PY" -c '
import sys
from pathlib import Path
import numpy as np
from rdkit import Chem
from metalrocs import (
    ShapeSet,
    apply_transform,
    overlay,
    overlay_batch,
    overlay_shards,
    score,
    score_batch,
)

work, evidence = map(Path, sys.argv[1:])
query = ShapeSet.from_sdf(work / "query.sdf")
library = ShapeSet.load(work / "library.mrocs", mmap=True)
fixed = score(query, library, scores_only=True)
fixed_self = score(query, query)
assert fixed.transform is None
assert fixed_self.transform.shape == (1, 4, 4)
np.testing.assert_allclose(fixed_self.transform[0], np.eye(4), atol=1e-6)
np.testing.assert_allclose(fixed_self.ref_tversky_combo[0], 2.0, atol=1e-4)
np.testing.assert_allclose(fixed_self.scaled_color[0], 1.0, atol=1e-4)

fitted = overlay(query, library, opt_param=0.5)
fitted_cg = overlay(query, library, opt_param=0.5, color_gradient=True)
row = int(fitted.combo.argmax())
assert row == 1 and fixed.shape_tanimoto[row] < 0.1
np.testing.assert_allclose([fitted.shape_tanimoto[row], fitted.color_tanimoto[row]], [1.0, 1.0], atol=1e-4)
np.testing.assert_allclose([fitted_cg.shape_tanimoto[row], fitted_cg.color_tanimoto[row]], [1.0, 1.0], atol=1e-4)
np.testing.assert_allclose(fitted.weighted_combo(0.7, 0.3)[row], 1.0, atol=1e-4)
best = fitted.best_per_molecule(library, by="combo", w_shape=0.7, w_color=0.3)
assert int(best.conf_index[row]) == row
np.testing.assert_allclose(best.weighted_combo(0.7, 0.3)[row], 1.0, atol=1e-4)

q_feats = np.array([[1.6, 0.0, 0.0], [0.0, 1.6, 0.0]])
theta = np.deg2rad(35.0)
rot_z = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
q_sym = ShapeSet.from_arrays([[0.0, 0.0, 0.0]], [1.7], feature_coords=q_feats, feature_types=[1, 2])
f_sym = ShapeSet.from_arrays([[0.0, 0.0, 0.0]], [1.7], feature_coords=q_feats @ rot_z.T, feature_types=[1, 2])
assert overlay(q_sym, f_sym, starts="current", opt_param=0.5, color_gradient=False, scores_only=True).color_tanimoto[0] < 0.7
cg_sym = overlay(q_sym, f_sym, starts="current", opt_param=0.5, color_gradient=True)
assert cg_sym.color_tanimoto[0] > 0.995 and cg_sym.shape_tanimoto[0] > 0.995

reference = Chem.SDMolSupplier(str(work / "query.sdf"), removeHs=False)[0]
source = Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False)[row]
expected = reference.GetConformer().GetPositions()
before = source.GetConformer().GetPositions().copy()
aligned = apply_transform(source, fitted.transform[row]).GetConformer().GetPositions()
np.testing.assert_allclose(aligned, expected, atol=1e-3)
np.testing.assert_array_equal(source.GetConformer().GetPositions(), before)

in_place = Chem.Mol(source)
assert apply_transform(in_place, fitted.transform[row], copy=False) is in_place
np.testing.assert_allclose(in_place.GetConformer().GetPositions(), expected, atol=1e-3)

for batch in (score_batch, overlay_batch):
    scores = batch(library, library, scores_only=True)
    assert scores.shape_tanimoto.shape == (3, 3)
    np.testing.assert_allclose(scores.shape_tanimoto.diagonal(), 1.0, atol=1e-4)

shards = list(overlay_shards(query, [work / "library.mrocs", work / "library.mrocs"], opt_param=0.5, color_gradient=True))
assert len(shards) == 2 and all(len(s) == 3 for s, _ in shards)
for _, shard_scores in shards:
    np.testing.assert_allclose(shard_scores.shape_tanimoto[0], fitted_cg.shape_tanimoto, atol=1e-5)
    np.testing.assert_allclose(shard_scores.color_tanimoto[0], fitted_cg.color_tanimoto, atol=1e-5)

inv_shift = np.eye(4)
inv_shift[:3, 3] = [-8.0, 3.0, -2.0]
explicit = overlay(query, library[row], initial_poses=inv_shift, max_preiters=0, max_postiters=0)
np.testing.assert_allclose(explicit.shape_tanimoto[0], 1.0, atol=1e-4)
np.testing.assert_allclose(explicit.transform[0], inv_shift, atol=1e-5)
current = overlay(query, library[row], starts="current", max_preiters=0, max_postiters=0)
np.testing.assert_allclose(current.transform[0], np.eye(4), atol=1e-6)
assert current.shape_tanimoto[0] < 0.1

xyz = [[-9.0, 0.0, 0.0], [9.0, 0.0, 0.0]]
two_site = ShapeSet.from_arrays(xyz, [1.5, 1.5], feature_coords=xyz, feature_types=[3, 3])
frag = ShapeSet.from_arrays([[2.0, 2.0, 2.0]], [1.5])
assert overlay(two_site, frag, scores_only=True).shape_tanimoto[0] == 0.0
for mode in ("atoms", "features", "rings"):
    np.testing.assert_allclose(overlay(two_site, frag, starts=mode, scores_only=True).shape_tanimoto[0], 0.5, atol=1e-5)

print(f"pose-python ok: fixed={fixed.shape_tanimoto[row]:.6f} fitted={fitted.shape_tanimoto[row]:.6f} cg_sym={cg_sym.color_tanimoto[0]:.6f}")
' "$MR_WORK" "$MR_EVIDENCE"
cat "$MR_EVIDENCE/pose-python.stdout"
```

The fit must move `matched-diol` to shape and color Tanimoto near `1`, match the query within `0.001 Å` via both copy and in-place transforms, recover exact rigid transforms under zero-iteration `initial_poses`, and find fragment overlap under `starts="atoms"`.

## Gotchas

- Both `score` and `overlay` require `len(query) == 1` (or a `ShapeQuery`); use `score_batch` and `overlay_batch` for multi-conformer queries.
- `color_gradient=True` requires a `bool` and is inactive at the default `opt_param=1.0`; pass `opt_param < 1.0` for joint shape and color gradient ascent.
- `scores_only=True` omits `transform`; leave it `False` when applying matrices or calling `write_aligned_sdf`.
- `overlay_shards` always yields `(Q, N_shard)` batch shapes, does not accept `initial_poses`, and requires `mmap=False` for legacy `.npz` archives.
- `initial_poses` requires `starts="inertial"` and proper rigid transforms (`det(R) = +1`), `best_per_molecule(..., w_shape, w_color)` applies weights only when `by="combo"`, and `apply_transform(..., copy=False)` mutates the RDKit molecule in place.
