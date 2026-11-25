from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metalrocs._shapeset import ShapeSet


@dataclass(frozen=True)
class Scores:
    """One row per database conformer.

    ``transform[k]`` maps database conformer ``k`` from its input coordinates
    onto the query's input coordinates at the pose that was scored.
    """

    shape_tanimoto: np.ndarray
    overlap: np.ndarray
    transform: np.ndarray


def score(query: ShapeSet, database: ShapeSet) -> Scores:
    """Score each database conformer where it sits, the way RDKit ``ScoreMol`` does."""
    _check_query(query)
    poses = _inverse(query.frame[0]) @ database.frame.astype(np.float64)
    overlap = database._gpu.score(query._gpu, np.ascontiguousarray(poses[:, :3], dtype=np.float32))
    transform = np.broadcast_to(np.eye(4, dtype=np.float32), (len(database), 4, 4))
    return Scores(_tanimoto(query, database, overlap), overlap, transform)


def overlay(query: ShapeSet, database: ShapeSet) -> Scores:
    """Find the pose of each database conformer that best overlays the query, shape only.

    The search is RDKit ``rdShapeAlign.AlignShapes`` with its default iteration counts,
    run on the GPU for every start pose.
    """
    _check_query(query)
    degenerate = query.degenerate_axes[0] | database.degenerate_axes
    overlap, pose, _ = database._gpu.overlay(query._gpu, degenerate.astype(np.uint8))
    moved = np.zeros((len(database), 4, 4))
    moved[:, :3] = pose
    moved[:, 3, 3] = 1
    transform = query.frame[0].astype(np.float64) @ moved @ _inverse(database.frame)
    return Scores(_tanimoto(query, database, overlap), overlap, transform.astype(np.float32))


def _check_query(query: ShapeSet) -> None:
    if len(query) != 1:
        raise ValueError(f"query must hold one conformer, got {len(query)}")


def _inverse(frame: np.ndarray) -> np.ndarray:
    """Inverse of rigid 4x4 transforms."""
    frame = np.asarray(frame, dtype=np.float64)
    rot = np.swapaxes(frame[..., :3, :3], -1, -2)
    inverse = np.zeros_like(frame)
    inverse[..., :3, :3] = rot
    inverse[..., :3, 3] = -(rot @ frame[..., :3, 3:4])[..., 0]
    inverse[..., 3, 3] = 1
    return inverse


def _tanimoto(query: ShapeSet, database: ShapeSet, overlap: np.ndarray) -> np.ndarray:
    overlap = overlap.astype(np.float64)
    union = float(query.self_overlap[0]) + database.self_overlap.astype(np.float64) - overlap
    return (overlap / union).astype(np.float32)
