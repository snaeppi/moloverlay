# Overlay and score poses

Python callers can measure similarity in the input coordinate system or find an alignment and apply its fit-to-query transform to a molecule.

## Sub-features

- `pose-score` measures the input pose without moving it.
- `pose-overlay` returns higher similarity and a transform for a displaced match.
- `pose-batch` scores or overlays all query and fit pairs with the query on the first axis.
- `pose-transform` copies a source conformer into the query frame.

## How to get to it (user POV)

- Import `score` or `score_batch` from `metalrocs` to evaluate existing poses.
- Import `overlay` or `overlay_batch` to find an alignment and pass a resulting matrix to `apply_transform`.

## Driving it with Python

Use the baseline query SDF and library archive. Compare fixed-pose and fitted scores. Read both SDF inputs and check the result of applying the returned matrix against the original query coordinates.

```bash
record pose-python "$MR_PY" -c '
import sys
from pathlib import Path
import numpy as np
from rdkit import Chem
from metalrocs import ShapeSet, apply_transform, overlay, overlay_batch, score, score_batch

work = Path(sys.argv[1])
query = ShapeSet.from_sdf(work / "query.sdf")
library = ShapeSet.load(work / "library.mrocs", mmap=True)
fixed = score(query, library, scores_only=True)
fitted = overlay(query, library)
row = int(fitted.shape_tanimoto.argmax())
assert row == 1, row
assert fixed.transform is None
assert fixed.shape_tanimoto[row] < 0.1, fixed.shape_tanimoto
np.testing.assert_allclose(fitted.shape_tanimoto[row], 1.0, atol=1e-4)

reference = Chem.SDMolSupplier(str(work / "query.sdf"), removeHs=False)[0]
source = Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False)[row]
before = source.GetConformer().GetPositions()
aligned = apply_transform(source, fitted.transform[row]).GetConformer().GetPositions()
np.testing.assert_allclose(aligned, reference.GetConformer().GetPositions(), atol=1e-3)
np.testing.assert_array_equal(source.GetConformer().GetPositions(), before)

for batch in (score_batch, overlay_batch):
    scores = batch(library, library, scores_only=True)
    assert scores.shape_tanimoto.shape == (3, 3)
    np.testing.assert_allclose(scores.shape_tanimoto.diagonal(), 1.0, atol=1e-4)
    print(batch.__name__, scores.shape_tanimoto.tolist())
print(f"matched-diol fixed={fixed.shape_tanimoto[row]:.6f} fitted={fitted.shape_tanimoto[row]:.6f}")
print(fitted.transform[row])
' "$MR_WORK"
```

The fit should take a nearly non-overlapping source pose to shape Tanimoto near `1`. Its transformed coordinates must match the query within `0.001 Å` while the source molecule keeps its displaced coordinates.

## Gotchas

- `score` expects both structures in the same frame and can legitimately give a low score to a displaced copy.
- `scores_only=True` omits transforms. Leave it off when applying a returned matrix.
- Keep record and atom ordering intact when checking coordinates.
