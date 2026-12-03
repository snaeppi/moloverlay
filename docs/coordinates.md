# Coordinates and transforms

Supply 3D Cartesian coordinates in ångströms. The `ShapeSet` stores heavy atoms and color feature centers in a conformer-local inertial frame. The original input coordinates define the external pose of each conformer.

## Layout and direction

Each result transform is a 4×4 homogeneous matrix with the rotation `R` in `T[:3, :3]`, the translation `t` in `T[:3, 3]`, and a bottom row of `[0, 0, 0, 1]`. It maps a database conformer from its input coordinates into the query's input coordinate system at the aligned pose.

For a column vector `p`, apply `R @ p + t`. For a NumPy array with one point per row, apply the equivalent calculation.

```python
aligned_xyz = input_xyz @ T[:3, :3].T + T[:3, 3]
```

Use `scores.transform[k]` for database row `k` from `overlay`. Use `scores.transform[q, k]` for row `k` and query `q` from `overlay_batch` or `overlay_shards`, and `hit.transform` from `screen(..., transforms=True)`. `score` and `score_batch` return identity transforms for fixed input poses. Those functions return `None` for transforms when you set `scores_only=True` (`transforms=False` in `screen`).

`initial_poses`, `electrostatic_score`, and `electrostatic_score_rdkit` accept matrices in the same fit-to-query direction. `starts="current"` starts at the identity. Enter `ShapeQuery` feature positions, exclusion centers, and the receptor molecule passed to `ShapeQuery.with_receptor` in the query's input coordinate system.

## What `ShapeSet.frame` represents

`database.frame[k]` maps database conformer `k` from its packed inertial coordinates back into its original input coordinates. If `P` is the pose from the database inertial frame into the query inertial frame, the public result is

```text
T = query.frame[q] @ P @ inverse(database.frame[k])
```

Use `frame` to inspect the original position of packed atoms or features. Apply the result's `transform` to the source conformer to move all its atoms, including hydrogens, onto the query.

## Chirality

The search uses rotations in SO(3). Within floating-point precision, `R.T @ R` is the identity and `det(R) = +1`. Translation and proper rotation preserve chirality. An enantiomer can score well by shape, but the transform cannot reflect one stereoisomer into the other.

[Algorithm and frame details](design.md)
