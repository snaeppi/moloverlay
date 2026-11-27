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
    transform: np.ndarray | None

    @property
    def combo(self) -> np.ndarray:
        return self.shape_tanimoto + self.color_tanimoto


@dataclass(frozen=True)
class Scores:
    """Scored rows for a database against one query or a query batch.

    For single-query calls, arrays have leading shape ``(N,)``; for batch
    calls, arrays have leading shape ``(Q, N)``. ``transform`` maps each
    database conformer from its input coordinates onto the query's input
    coordinates at the scored pose, or is ``None`` when ``scores_only=True``.
    ``color_tanimoto`` is the color Tanimoto at that pose, and 0 when the two
    conformers share no feature type.
    """

    shape_tanimoto: np.ndarray
    color_tanimoto: np.ndarray
    overlap: np.ndarray
    transform: np.ndarray | None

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
            transform=None if self.transform is None else self.transform[sel],
        )


def score(query: ShapeSet, database: ShapeSet, *, scores_only: bool = False) -> Scores:
    """Score each database conformer where it sits, the way RDKit ``ScoreMol`` does."""
    _check_query(query)
    return _first(score_batch(query, database, scores_only=scores_only))


def score_batch(
    queries: ShapeSet, database: ShapeSet, *, scores_only: bool = False
) -> Scores:
    """Score every ``(query, database)`` conformer pair where each sits, returning shape ``(Q, N)``."""
    shape, color, overlap = database._gpu.score(queries._gpu)
    transform = (
        None
        if scores_only
        else np.broadcast_to(
            np.eye(4, dtype=np.float32), (len(queries), len(database), 4, 4)
        )
    )
    return Scores(
        shape_tanimoto=shape,
        color_tanimoto=color,
        overlap=overlap,
        transform=transform,
    )


def overlay(
    query: ShapeSet,
    database: ShapeSet,
    *,
    opt_param: float = 1.0,
    scores_only: bool = False,
) -> Scores:
    """Find the pose of each database conformer that best overlays the query's shape and color.

    The search matches RDKit ``rdShapeAlign.AlignShapes``, start pruning included,
    ranking poses by ``opt_param * shape_tanimoto + (1 - opt_param) * color_tanimoto``.
    Pass ``scores_only=True`` to omit allocating and computing ``(N, 4, 4)`` transforms.
    """
    _check_query(query)
    return _first(overlay_batch(query, database, opt_param=opt_param, scores_only=scores_only))


def overlay_batch(
    queries: ShapeSet,
    database: ShapeSet,
    *,
    opt_param: float = 1.0,
    scores_only: bool = False,
) -> Scores:
    """Overlay ``queries`` onto ``database`` in one GPU dispatch, ranking poses by ``opt_param``.

    Pass ``scores_only=True`` to omit allocating and computing ``(Q, N, 4, 4)`` transforms.
    """
    opt = _check_opt_param(opt_param)
    shape, color, overlap, transform, _, _ = database._gpu.overlay(
        queries._gpu, opt, scores_only, False
    )
    return Scores(
        shape_tanimoto=shape,
        color_tanimoto=color,
        overlap=overlap,
        transform=transform,
    )


def _search(query: ShapeSet, database: ShapeSet, *, opt_param: float = 1.0) -> tuple:
    _check_query(query)
    return tuple(item[0] for item in _search_batch(query, database, opt_param=opt_param))


def _search_batch(queries: ShapeSet, database: ShapeSet, *, opt_param: float = 1.0) -> tuple:
    opt = _check_opt_param(opt_param)
    _, color, overlap, transform, evaluations, steps = database._gpu.overlay(
        queries._gpu, opt, False, True
    )
    return overlap, color, transform, evaluations, steps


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
        transform=None if scores.transform is None else scores.transform[0],
    )


def apply_transform(mol, transform: np.ndarray, conf_id: int = -1, *, copy: bool = True):
    """Apply a ``(4, 4)`` rigid transform matrix to an RDKit conformer."""
    mat64 = _as_float64_array(transform, "transform", shape=(4, 4))

    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms

    out = Chem.Mol(mol) if copy else mol
    rdMolTransforms.TransformConformer(out.GetConformer(int(conf_id)), mat64)
    return out
