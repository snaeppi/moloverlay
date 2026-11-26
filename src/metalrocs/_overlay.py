from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metalrocs._shapeset import ShapeSet


@dataclass(frozen=True)
class Scores:
    """One row per database conformer.

    ``transform[k]`` maps database conformer ``k`` from its input coordinates
    onto the query's input coordinates at the pose that was scored.
    ``color_tanimoto[k]`` is the color Tanimoto at that pose, and 0 when the
    two conformers share no feature type.
    """

    shape_tanimoto: np.ndarray
    color_tanimoto: np.ndarray
    overlap: np.ndarray
    transform: np.ndarray


def score(query: ShapeSet, database: ShapeSet) -> Scores:
    """Score each database conformer where it sits, the way RDKit ``ScoreMol`` does."""
    _check_query(query)
    poses = _invert_rigid(query.frame[0]) @ database.frame.astype(np.float64)
    overlap, color = database._gpu.score(query._gpu, np.ascontiguousarray(poses[:, :3], dtype=np.float32))
    transform = np.broadcast_to(np.eye(4, dtype=np.float32), (len(database), 4, 4))
    return _scores(query, database, overlap, color, transform)


def overlay(query: ShapeSet, database: ShapeSet) -> Scores:
    """Find the pose of each database conformer that best overlays the query's shape.

    The search is RDKit ``rdShapeAlign.AlignShapes`` with its defaults, run on the GPU,
    start pruning included. It climbs the shape overlap only, and the color Tanimoto is
    scored at the best shape pose. That is what RDKit does with ``opt_param=1.0``, its
    default and the only setting metal-rocs supports.
    """
    overlap, color, pose, *_ = _search(query, database)
    moved = np.zeros((len(database), 4, 4))
    moved[:, :3] = pose
    moved[:, 3, 3] = 1
    transform = query.frame[0].astype(np.float64) @ moved @ _invert_rigid(database.frame)
    return _scores(query, database, overlap, color, transform.astype(np.float32))


def _search(query: ShapeSet, database: ShapeSet) -> tuple:
    """Best overlap, color overlap at that pose, pose, evaluations, and pair steps per lane, per conformer."""
    _check_query(query)
    degenerate = query.degenerate_axes[0] | database.degenerate_axes
    self_sum = np.float64(query.self_overlap[0]) + database.self_overlap
    return database._gpu.overlay(query._gpu, degenerate.astype(np.uint8), self_sum.astype(np.float32))


def _check_query(query: ShapeSet) -> None:
    if len(query) != 1:
        raise ValueError(f"query must hold one conformer, got {len(query)}")


def _invert_rigid(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame, dtype=np.float64)
    rot = np.swapaxes(frame[..., :3, :3], -1, -2)
    inverse = np.zeros_like(frame)
    inverse[..., :3, :3] = rot
    inverse[..., :3, 3] = -(rot @ frame[..., :3, 3:4])[..., 0]
    inverse[..., 3, 3] = 1
    return inverse


def _scores(query: ShapeSet, database: ShapeSet, overlap, color, transform) -> Scores:
    return Scores(
        shape_tanimoto=_tanimoto(query.self_overlap[0], database.self_overlap, overlap),
        color_tanimoto=_tanimoto(query.self_color[0], database.self_color, color),
        overlap=overlap,
        transform=transform,
    )


def _tanimoto(query_self: float, database_self: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    overlap = overlap.astype(np.float64)
    union = float(query_self) + database_self.astype(np.float64) - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0).astype(np.float32)
