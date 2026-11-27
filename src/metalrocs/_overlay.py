from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from metalrocs import _core
from metalrocs._shapeset import ShapeSet, _as_float64_array


@dataclass(frozen=True)
class MoleculeScores:
    """Best-conformer scores per unique molecule in ``database.mol_index``."""

    mol_index: np.ndarray
    conf_index: np.ndarray
    conf_id: np.ndarray
    shape_tanimoto: np.ndarray
    color_tanimoto: np.ndarray
    overlap: np.ndarray
    transform: np.ndarray

    @property
    def combo(self) -> np.ndarray:
        return self.shape_tanimoto + self.color_tanimoto


@dataclass(frozen=True)
class Scores:
    """Scored rows for a database against one query or a query batch.

    For single-query calls, arrays have leading shape ``(N,)``; for batch
    calls, arrays have leading shape ``(Q, N)``. ``transform`` maps each
    database conformer from its input coordinates onto the query's input
    coordinates at the scored pose. ``color_tanimoto`` is the color Tanimoto
    at that pose, and 0 when the two conformers share no feature type.
    """

    shape_tanimoto: np.ndarray
    color_tanimoto: np.ndarray
    overlap: np.ndarray
    transform: np.ndarray

    @property
    def combo(self) -> np.ndarray:
        return self.shape_tanimoto + self.color_tanimoto

    def best_per_molecule(
        self, database: ShapeSet, *, by: Literal["combo", "shape", "color"] = "combo"
    ) -> MoleculeScores:
        """Reduce conformer scores to the best conformer per molecule in ``database``."""
        if len(database) != self.shape_tanimoto.shape[-1]:
            raise ValueError(
                f"database length ({len(database)}) does not match scores length ({self.shape_tanimoto.shape[-1]})"
            )
        metrics = {
            "combo": self.combo,
            "shape": self.shape_tanimoto,
            "color": self.color_tanimoto,
        }
        if by not in metrics:
            raise ValueError(f"by must be 'combo', 'shape', or 'color', got {by!r}")
        metric = metrics[by]
        is_1d = self.shape_tanimoto.ndim == 1
        metric_2d = np.ascontiguousarray(metric[None, :] if is_1d else metric, dtype=np.float32)
        unique_mols, inv = np.unique(database.mol_index, return_inverse=True)
        best_conf_2d = _core.argmax_by_group(
            metric_2d, np.ascontiguousarray(inv, dtype=np.int32), len(unique_mols)
        )

        conf_idx = best_conf_2d[0] if is_1d else best_conf_2d
        sel = conf_idx if is_1d else (np.arange(self.shape_tanimoto.shape[0])[:, None], conf_idx)
        return MoleculeScores(
            mol_index=np.ascontiguousarray(unique_mols, dtype=np.int32),
            conf_index=conf_idx,
            conf_id=database.conf_id[conf_idx],
            shape_tanimoto=self.shape_tanimoto[sel],
            color_tanimoto=self.color_tanimoto[sel],
            overlap=self.overlap[sel],
            transform=self.transform[sel],
        )


def score(query: ShapeSet, database: ShapeSet) -> Scores:
    """Score each database conformer where it sits, the way RDKit ``ScoreMol`` does."""
    _check_query(query)
    return _first(score_batch(query, database))


def score_batch(queries: ShapeSet, database: ShapeSet) -> Scores:
    """Score every ``(query, database)`` conformer pair where each sits, returning shape ``(Q, N)``."""
    _check_batch_size(queries, database)
    poses = _invert_rigid(queries.frame)[:, None] @ database.frame[None, :].astype(np.float64)
    overlap, color = database._gpu.score(
        queries._gpu, np.ascontiguousarray(poses[:, :, :3], dtype=np.float32)
    )
    transform = np.broadcast_to(
        np.eye(4, dtype=np.float32), (len(queries), len(database), 4, 4)
    )
    return _scores_batch(queries, database, overlap, color, transform)


def overlay(query: ShapeSet, database: ShapeSet, *, opt_param: float = 1.0) -> Scores:
    """Find the pose of each database conformer that best overlays the query's shape and color.

    The search matches RDKit ``rdShapeAlign.AlignShapes``, start pruning included,
    ranking poses by ``opt_param * shape_tanimoto + (1 - opt_param) * color_tanimoto``.
    """
    _check_query(query)
    return _first(overlay_batch(query, database, opt_param=opt_param))


def overlay_batch(
    queries: ShapeSet, database: ShapeSet, *, opt_param: float = 1.0
) -> Scores:
    """Overlay ``queries`` onto ``database`` in one GPU dispatch, ranking poses by ``opt_param``."""
    overlap, color, pose, *_ = _search_batch(queries, database, opt_param=opt_param)
    moved = np.zeros((len(queries), len(database), 4, 4))
    moved[:, :, :3] = pose
    moved[:, :, 3, 3] = 1
    transform = (
        queries.frame[:, None].astype(np.float64)
        @ moved
        @ _invert_rigid(database.frame)[None, :]
    )
    return _scores_batch(queries, database, overlap, color, transform.astype(np.float32))


def _search(query: ShapeSet, database: ShapeSet, *, opt_param: float = 1.0) -> tuple:
    """Best overlap, color overlap at that pose, pose, evaluations, and pair steps per lane, per conformer."""
    _check_query(query)
    return tuple(item[0] for item in _search_batch(query, database, opt_param=opt_param))


def _search_batch(queries: ShapeSet, database: ShapeSet, *, opt_param: float = 1.0) -> tuple:
    opt = _check_opt_param(opt_param)
    _check_batch_size(queries, database)
    return database._gpu.overlay(
        queries._gpu,
        queries.degenerate_axes.astype(np.uint8),
        database.degenerate_axes.astype(np.uint8),
        queries.self_overlap,
        database.self_overlap,
        queries.self_color,
        database.self_color,
        opt,
    )


def _check_opt_param(opt_param: float) -> float:
    if isinstance(opt_param, (bool, np.bool_)):
        raise ValueError(f"opt_param must be in [0.0, 1.0], got {opt_param!r}")
    try:
        value = float(opt_param)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"opt_param must be in [0.0, 1.0], got {opt_param!r}") from exc
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"opt_param must be in [0.0, 1.0], got {opt_param!r}")
    return value


def _check_batch_size(queries: ShapeSet, database: ShapeSet) -> None:
    poses_bytes = len(queries) * len(database) * 48
    limit = _core.max_buffer_length()
    if poses_bytes > limit:
        raise ValueError(
            f"batch pose buffer ({poses_bytes} bytes) exceeds Metal maxBufferLength ({limit} bytes)"
        )


def _check_query(query: ShapeSet) -> None:
    if len(query) != 1:
        raise ValueError(
            f"query must hold one conformer, got {len(query)}; use overlay_batch or score_batch for multiple queries"
        )


def _first(scores: Scores) -> Scores:
    return Scores(
        shape_tanimoto=scores.shape_tanimoto[0],
        color_tanimoto=scores.color_tanimoto[0],
        overlap=scores.overlap[0],
        transform=scores.transform[0],
    )


def _invert_rigid(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame, dtype=np.float64)
    rot = np.swapaxes(frame[..., :3, :3], -1, -2)
    inverse = np.zeros_like(frame)
    inverse[..., :3, :3] = rot
    inverse[..., :3, 3] = -(rot @ frame[..., :3, 3:4])[..., 0]
    inverse[..., 3, 3] = 1
    return inverse


def _scores_batch(queries: ShapeSet, database: ShapeSet, overlap, color, transform) -> Scores:
    return Scores(
        shape_tanimoto=_tanimoto_batch(queries.self_overlap, database.self_overlap, overlap),
        color_tanimoto=_tanimoto_batch(queries.self_color, database.self_color, color),
        overlap=overlap,
        transform=transform,
    )


def _tanimoto_batch(query_self: np.ndarray, database_self: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    overlap = overlap.astype(np.float64)
    union = query_self[:, None].astype(np.float64) + database_self[None, :].astype(np.float64) - overlap
    tanimoto = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    return np.clip(tanimoto, 0.0, 1.0).astype(np.float32)


def apply_transform(mol, transform: np.ndarray, conf_id: int = -1, *, copy: bool = True):
    """Apply a ``(4, 4)`` rigid transform matrix to an RDKit conformer."""
    mat64 = _as_float64_array(transform, "transform", shape=(4, 4))

    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms

    out = Chem.Mol(mol) if copy else mol
    rdMolTransforms.TransformConformer(out.GetConformer(int(conf_id)), mat64)
    return out
