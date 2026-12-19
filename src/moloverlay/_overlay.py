from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from operator import index
from os import PathLike
from typing import Literal, TypeVar, get_args

import numpy as np

from moloverlay import _core
from moloverlay._query import ShapeQuery
from moloverlay._shapeset import ShapeSet, _as_float64_array

_RankingMetric = Literal[
    "combo", "shape", "color",
    "ref_tversky", "ref_color_tversky", "ref_tversky_combo",
    "fit_tversky", "fit_color_tversky", "fit_tversky_combo",
    "scaled_color",
]
_Starts = Literal["inertial", "current", "atoms", "features", "rings"]
_PendingContext = TypeVar("_PendingContext")


@dataclass(frozen=True)
class _SelfOverlaps:
    ref_shape: np.ndarray
    ref_color: np.ndarray
    fit_shape: np.ndarray
    fit_color: np.ndarray


class _Similarity:
    shape_tanimoto: np.ndarray
    color_tanimoto: np.ndarray
    overlap: np.ndarray
    color_overlap: np.ndarray | None
    clash_overlap: np.ndarray | None
    _self_overlaps: _SelfOverlaps | None

    @property
    def combo(self) -> np.ndarray:
        return self.shape_tanimoto + self.color_tanimoto

    def weighted_combo(self, w_shape: float = 1.0, w_color: float = 1.0) -> np.ndarray:
        """Return weighted Tanimoto. The weights' absolute sum must fit in float32."""
        shape, color = _check_combo_weights(w_shape, w_color)
        if shape == color == 1.0:
            return self.combo
        return shape * self.shape_tanimoto + color * self.color_tanimoto

    def _volumes(self) -> _SelfOverlaps:
        if self._self_overlaps is None:
            raise ValueError("Tversky and ScaledColor require scores from score or overlay")
        return self._self_overlaps

    def _shape_tversky(self, ref_weight: float, fit_weight: float) -> np.ndarray:
        v = self._volumes()
        return _divide_overlap(self.overlap, ref_weight * v.ref_shape + fit_weight * v.fit_shape)

    def _color_tversky(self, ref_weight: float, fit_weight: float) -> np.ndarray:
        v = self._volumes()
        return self._color_ratio(ref_weight * v.ref_color + fit_weight * v.fit_color)

    def _color_ratio(self, denominator: np.ndarray) -> np.ndarray:
        if self.color_overlap is None:
            raise ValueError("color overlap is unavailable")
        return _divide_overlap(self.color_overlap, denominator)

    @property
    def ref_tversky(self) -> np.ndarray:
        """Shape overlap weighted 0.95 toward the query's self-overlap."""
        return self._shape_tversky(0.95, 0.05)

    @property
    def fit_tversky(self) -> np.ndarray:
        """Shape overlap weighted 0.95 toward the fit's self-overlap."""
        return self._shape_tversky(0.05, 0.95)

    @property
    def ref_color_tversky(self) -> np.ndarray:
        return self._color_tversky(0.95, 0.05)

    @property
    def fit_color_tversky(self) -> np.ndarray:
        return self._color_tversky(0.05, 0.95)

    @property
    def ref_tversky_combo(self) -> np.ndarray:
        return self.ref_tversky + self.ref_color_tversky

    @property
    def fit_tversky_combo(self) -> np.ndarray:
        return self.fit_tversky + self.fit_color_tversky

    @property
    def scaled_color(self) -> np.ndarray:
        """Color overlap divided by the query's self-color, or zero without query features."""
        return self._color_ratio(self._volumes().ref_color)

    def _select_rows(self, query_index: int | None, rows: slice | np.ndarray) -> Scores:
        key = rows if query_index is None else (query_index, rows)
        volumes = self._self_overlaps
        if volumes is not None:
            query = slice(None) if query_index is None else query_index
            fit = rows if volumes.fit_shape.ndim == 1 else key
            volumes = _SelfOverlaps(
                volumes.ref_shape[query],
                volumes.ref_color[query],
                volumes.fit_shape[fit],
                volumes.fit_color[fit],
            )
        return Scores(
            shape_tanimoto=self.shape_tanimoto[key],
            color_tanimoto=self.color_tanimoto[key],
            overlap=self.overlap[key],
            transform=None if self.transform is None else self.transform[key],
            color_overlap=None if self.color_overlap is None else self.color_overlap[key],
            clash_overlap=None if self.clash_overlap is None else self.clash_overlap[key],
            _self_overlaps=volumes,
        )


def _divide_overlap(overlap: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(overlap, denominator, out=np.zeros_like(overlap), where=denominator > 0)


@dataclass(frozen=True)
class MoleculeScores(_Similarity):
    """Best-conformer scores per unique molecule in ``database.mol_index``."""

    mol_index: np.ndarray
    conf_index: np.ndarray
    conf_id: np.ndarray
    shape_tanimoto: np.ndarray
    color_tanimoto: np.ndarray
    overlap: np.ndarray
    transform: np.ndarray | None
    color_overlap: np.ndarray | None = field(default=None, kw_only=True)
    clash_overlap: np.ndarray | None = field(default=None, kw_only=True)
    _self_overlaps: _SelfOverlaps | None = field(default=None, kw_only=True, repr=False)


@dataclass(frozen=True)
class Scores(_Similarity):
    """Scored rows for a database against one query or a query batch.

    For single-query calls, arrays have leading shape ``(N,)``; for batch
    calls, arrays have leading shape ``(Q, N)``. ``transform`` maps each
    database conformer from its input coordinates onto the query's input
    coordinates at the scored pose, or is ``None`` when ``scores_only=True``.
    ``color_tanimoto`` and raw ``color_overlap`` are zero when no feature types
    interact. ``clash_overlap`` holds the raw overlap with query exclusions
    when present. Tversky and ScaledColor can exceed 1.
    """

    shape_tanimoto: np.ndarray
    color_tanimoto: np.ndarray
    overlap: np.ndarray
    transform: np.ndarray | None

    color_overlap: np.ndarray | None = field(default=None, kw_only=True)
    clash_overlap: np.ndarray | None = field(default=None, kw_only=True)
    _self_overlaps: _SelfOverlaps | None = field(default=None, kw_only=True, repr=False)

    def best_per_molecule(
        self,
        database: ShapeSet,
        *,
        by: _RankingMetric = "combo",
        w_shape: float = 1.0,
        w_color: float = 1.0,
    ) -> MoleculeScores:
        """Keep the best conformer per molecule. Weights apply when ``by="combo"``."""
        if len(database) != self.shape_tanimoto.shape[-1]:
            raise ValueError(
                f"database length ({len(database)}) does not match scores length ({self.shape_tanimoto.shape[-1]})"
            )
        _check_ranking_metric(by)
        metric = _ranking_values(self, by, w_shape, w_color)
        is_1d = self.shape_tanimoto.ndim == 1
        metric_2d = np.ascontiguousarray(metric[None, :] if is_1d else metric, dtype=np.float32)
        unique_mols, inv = np.unique(database.mol_index, return_inverse=True)
        best_conf_2d = _core.argmax_by_group(
            metric_2d, np.ascontiguousarray(inv, dtype=np.int32), len(unique_mols)
        )

        conf_idx = best_conf_2d[0] if is_1d else best_conf_2d
        sel = conf_idx if is_1d else (np.arange(self.shape_tanimoto.shape[0])[:, None], conf_idx)
        v = self._self_overlaps
        volumes = (
            None if v is None
            else _SelfOverlaps(v.ref_shape, v.ref_color, v.fit_shape[conf_idx], v.fit_color[conf_idx])
        )
        return MoleculeScores(
            mol_index=np.ascontiguousarray(unique_mols, dtype=np.int32),
            conf_index=conf_idx,
            conf_id=database.conf_id[conf_idx],
            shape_tanimoto=self.shape_tanimoto[sel],
            color_tanimoto=self.color_tanimoto[sel],
            overlap=self.overlap[sel],
            transform=None if self.transform is None else self.transform[sel],
            color_overlap=None if self.color_overlap is None else self.color_overlap[sel],
            clash_overlap=None if self.clash_overlap is None else self.clash_overlap[sel],
            _self_overlaps=volumes,
        )


def score(query: ShapeSet | ShapeQuery, database: ShapeSet, *, scores_only: bool = False) -> Scores:
    """Score each database conformer where it sits, the way RDKit ``ScoreMol`` does."""
    _check_query(query)
    return _first(score_batch(query, database, scores_only=scores_only))


def score_batch(
    queries: ShapeSet | ShapeQuery, database: ShapeSet, *, scores_only: bool = False
) -> Scores:
    """Score every ``(query, database)`` conformer pair where each sits, returning shape ``(Q, N)``."""
    queries, exclusions = _query_data(queries)
    _check_force_fields(queries, database)
    shape, color, overlap, color_overlap, clash_overlap = database._gpu.score(queries._gpu, exclusions)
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
        color_overlap=color_overlap,
        clash_overlap=clash_overlap,
        _self_overlaps=_batch_self_overlaps(queries, database),
    )


def overlay(
    query: ShapeSet | ShapeQuery,
    database: ShapeSet,
    *,
    opt_param: float = 1.0,
    max_preiters: int = 10,
    max_postiters: int = 30,
    starts: _Starts = "inertial",
    initial_poses: np.ndarray | None = None,
    clash_weight: float = 0.0,
    color_gradient: bool = False,
    scores_only: bool = False,
) -> Scores:
    """Find the pose of each database conformer that best overlays the query's shape and color.

    The search matches RDKit ``rdShapeAlign.AlignShapes``, start pruning included,
    ranking poses by ``opt_param * shape_tanimoto + (1 - opt_param) * color_tanimoto``.
    Pass ``color_gradient=True`` with ``opt_param < 1.0`` to include the analytic
    color Gaussian gradient inside the line search.
    ``max_preiters`` limits the search on every start. ``max_postiters`` limits
    the refinement on the starts that survive pruning.
    ``starts="current"`` refines the input pose. Explicit ``initial_poses``
    map fit input coordinates to query input coordinates. Supply a single
    matrix, a shared ``(S, 4, 4)`` stack, or ``(N, S, 4, 4)`` per fit.
    Pass ``scores_only=True`` to omit allocating and computing ``(N, 4, 4)`` transforms.
    """
    _check_query(query)
    if initial_poses is not None and np.ndim(initial_poses) == 4:
        initial_poses = np.asarray(initial_poses)[None]
    return _first(overlay_batch(
        query, database, opt_param=opt_param, max_preiters=max_preiters,
        max_postiters=max_postiters, starts=starts, initial_poses=initial_poses,
        clash_weight=clash_weight, color_gradient=color_gradient, scores_only=scores_only,
    ))


def overlay_batch(
    queries: ShapeSet | ShapeQuery,
    database: ShapeSet,
    *,
    opt_param: float = 1.0,
    max_preiters: int = 10,
    max_postiters: int = 30,
    starts: _Starts = "inertial",
    initial_poses: np.ndarray | None = None,
    clash_weight: float = 0.0,
    color_gradient: bool = False,
    scores_only: bool = False,
) -> Scores:
    """Overlay ``queries`` onto ``database`` in one GPU dispatch, ranking poses by ``opt_param``.

    ``starts="atoms"``, ``"features"``, or ``"rings"`` adds translations at
    query atom, feature, or ring-feature centers. ``initial_poses`` accepts
    shared matrices or ``(Q, N, S, 4, 4)`` matrices for individual pairs.
    ``clash_weight`` subtracts weighted pocket overlap from the search objective
    when the query is a ``ShapeQuery`` with exclusions. Pass ``color_gradient=True``
    with ``opt_param < 1.0`` to include the analytic color Gaussian gradient in the
    line search.
    Pass ``scores_only=True`` to omit allocating and computing ``(Q, N, 4, 4)`` transforms.
    """
    opt = _check_opt_param(opt_param)
    use_color_grad = _check_bool(color_gradient, "color_gradient")
    pre, post = _check_iterations(max_preiters, max_postiters)
    mode = _start_mode(starts)
    queries, exclusions = _query_data(queries)
    penalty = _check_clash_weight(clash_weight, exclusions)
    poses, count = _prepare_initial_poses(initial_poses, len(queries), len(database), starts)
    _check_force_fields(queries, database)
    result = database._gpu.overlay(
        queries._gpu, opt, scores_only, False, pre, post, mode, poses, count, exclusions, penalty,
        use_color_grad,
    )
    return _overlay_scores(queries, database, result)


def overlay_shards(
    queries: ShapeSet | ShapeQuery,
    shards: Iterable[str | PathLike[str]],
    *,
    opt_param: float = 1.0,
    max_preiters: int = 10,
    max_postiters: int = 30,
    starts: _Starts = "inertial",
    clash_weight: float = 0.0,
    color_gradient: bool = False,
    scores_only: bool = False,
    mmap: bool = True,
) -> Iterator[tuple[ShapeSet, Scores]]:
    """Yield each archive and its batch scores in input order.

    Load and submit one shard ahead while Metal overlays the current shard.
    Results are shard-local and use the archive's original molecule indices.
    Pass ``mmap=False`` to copy archive arrays into memory instead of memory-mapping.
    """
    opt = _check_opt_param(opt_param)
    use_color_grad = _check_bool(color_gradient, "color_gradient")
    pre, post = _check_iterations(max_preiters, max_postiters)
    mode = _start_mode(starts)
    queries, exclusions = _query_data(queries)
    penalty = _check_clash_weight(clash_weight, exclusions)

    def submit_shards():
        for path in shards:
            database = ShapeSet.load(path, mmap=mmap)
            _check_force_fields(queries, database)
            yield database, database._gpu._submit_overlay(
                queries._gpu, opt, scores_only, False, pre, post, mode,
                exclusions=exclusions, clash_weight=penalty, color_gradient=use_color_grad,
            )

    for database, result in _finish_overlays(submit_shards()):
        yield database, _overlay_scores(queries, database, result)


def _finish_overlays(
    pending: Iterator[tuple[_PendingContext, _core._PendingOverlay]],
) -> Iterator[tuple[_PendingContext, tuple]]:
    current = next(pending, None)
    while current is not None:
        context, command = current
        try:
            current = next(pending, None)
        except Exception:
            yield context, command.result()
            raise
        yield context, command.result()


def _overlay_scores(
    queries: ShapeSet,
    database: ShapeSet,
    result: tuple,
    q_rows: slice = slice(None),
    db_rows: slice = slice(None),
) -> Scores:
    shape, color, overlap, color_overlap, transform, _, _, clash_overlap = result
    return Scores(
        shape_tanimoto=shape,
        color_tanimoto=color,
        overlap=overlap,
        transform=transform,
        color_overlap=color_overlap,
        clash_overlap=clash_overlap,
        _self_overlaps=_batch_self_overlaps(queries, database, q_rows, db_rows),
    )


def _search(query: ShapeSet, database: ShapeSet, *, opt_param: float = 1.0) -> tuple:
    _check_query(query)
    return tuple(item[0] for item in _search_batch(query, database, opt_param=opt_param))


def _search_batch(queries: ShapeSet, database: ShapeSet, *, opt_param: float = 1.0) -> tuple:
    opt = _check_opt_param(opt_param)
    _check_force_fields(queries, database)
    _, color, overlap, _, transform, evaluations, steps, _ = database._gpu.overlay(
        queries._gpu, opt, False, True
    )
    return overlap, color, transform, evaluations, steps


def _check_combo_weights(w_shape: float, w_color: float) -> tuple[float, float]:
    if isinstance(w_shape, (bool, np.bool_)) or isinstance(w_color, (bool, np.bool_)):
        raise ValueError("combo weights must be real numbers")
    try:
        shape, color = float(w_shape), float(w_color)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("combo weights must be real numbers") from exc
    if not (np.isfinite(shape) and np.isfinite(color)) or abs(shape) + abs(color) > float(np.finfo(np.float32).max):
        raise ValueError("combo weights must have a finite absolute sum within float32 range")
    return shape, color


def _check_bool(value: object, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"{name} must be a boolean")


def _check_opt_param(opt_param: float) -> float:
    if isinstance(opt_param, (bool, np.bool_)):
        raise ValueError(f"opt_param must be in [0.0, 1.0], got {opt_param!r}")
    try:
        value = float(opt_param)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"opt_param must be in [0.0, 1.0], got {opt_param!r}") from exc
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"opt_param must be in [0.0, 1.0], got {opt_param!r}")
    return value


def _check_query(query: ShapeSet | ShapeQuery) -> None:
    if isinstance(query, ShapeSet) and len(query) != 1:
        raise ValueError(
            f"query must hold one conformer, got {len(query)}; use overlay_batch or score_batch for multiple queries"
        )


def _query_data(query: ShapeSet | ShapeQuery) -> tuple[ShapeSet, np.ndarray | None]:
    if isinstance(query, ShapeQuery):
        return query.shape, query._gpu_exclusions
    return query, None


def _check_clash_weight(value: float, exclusions: np.ndarray | None) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("clash_weight must be nonnegative and fit in float32")
    try:
        weight = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("clash_weight must be nonnegative and fit in float32") from exc
    if not 0 <= weight <= np.finfo(np.float32).max:
        raise ValueError("clash_weight must be nonnegative and fit in float32")
    if weight and exclusions is None:
        raise ValueError("positive clash_weight requires a ShapeQuery with exclusions")
    return weight


def _check_force_fields(queries: ShapeSet, database: ShapeSet) -> None:
    if len(queries.features) and len(database.features) and queries.force_field != database.force_field:
        raise ValueError("color force fields must match when both sets have color features")


def _check_iterations(max_preiters: int, max_postiters: int) -> tuple[int, int]:
    counts = []
    for name, value in (("max_preiters", max_preiters), ("max_postiters", max_postiters)):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a nonnegative integer")
        try:
            count = index(value)
        except TypeError as exc:
            raise ValueError(f"{name} must be a nonnegative integer") from exc
        if count < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
        counts.append(count)
    pre, post = counts
    if pre + post > np.iinfo(np.uint32).max:
        raise ValueError("total optimizer iterations exceed uint32 range")
    return pre, post


def _start_mode(starts: _Starts) -> int:
    try:
        return get_args(_Starts).index(starts)
    except ValueError as exc:
        raise ValueError(f"unknown starts mode {starts!r}") from exc


def _prepare_initial_poses(value: np.ndarray | None, q: int, n: int, starts: _Starts):
    if value is None:
        return None, 0
    if starts != "inertial":
        raise ValueError("initial_poses requires starts='inertial'")
    poses = _as_float64_array(value, "initial_poses")
    if poses.ndim == 2:
        poses = poses[None]
    if (
        poses.shape[-2:] != (4, 4)
        or poses.ndim not in (3, 5)
        or (poses.ndim == 5 and poses.shape[:2] != (q, n))
        or poses.shape[-3] == 0
    ):
        raise ValueError("initial_poses must have shape (4, 4), (S, 4, 4), or (Q, N, S, 4, 4)")
    count = poses.shape[-3]
    flat = poses.reshape(-1, 4, 4)
    rotation = flat[:, :3, :3]
    if (
        not np.allclose(flat[:, 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0)
        or not np.allclose(rotation @ rotation.swapaxes(1, 2), np.eye(3), atol=1e-5, rtol=0)
        or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("initial_poses must be proper rigid transforms")
    with np.errstate(over="ignore"):
        rows = np.ascontiguousarray(flat[:, :3], dtype=np.float32)
    if not np.isfinite(rows).all():
        raise ValueError("initial_poses must fit in float32")
    return rows, count


def _first(scores: Scores) -> Scores:
    return scores._select_rows(0, slice(None))


def _batch_self_overlaps(
    queries: ShapeSet,
    database: ShapeSet,
    q_rows: slice = slice(None),
    db_rows: slice = slice(None),
) -> _SelfOverlaps:
    return _SelfOverlaps(
        queries.self_overlap[q_rows, None], queries.self_color[q_rows, None],
        database.self_overlap[db_rows], database.self_color[db_rows],
    )


def _check_ranking_metric(by: str) -> None:
    if by not in get_args(_RankingMetric):
        raise ValueError(f"unknown ranking metric {by!r}; expected one of {get_args(_RankingMetric)}")


def _ranking_values(
    scores: Scores, by: _RankingMetric, w_shape: float = 1.0, w_color: float = 1.0,
) -> np.ndarray:
    if by == "combo":
        return scores.weighted_combo(w_shape, w_color)
    aliases = {"shape": "shape_tanimoto", "color": "color_tanimoto"}
    return getattr(scores, aliases.get(by, by))


def apply_transform(mol, transform: np.ndarray, conf_id: int = -1, *, copy: bool = True):
    """Apply a ``(4, 4)`` rigid transform matrix to an RDKit conformer."""
    mat64 = _as_float64_array(transform, "transform", shape=(4, 4))

    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms

    out = Chem.Mol(mol) if copy else mol
    rdMolTransforms.TransformConformer(out.GetConformer(int(conf_id)), mat64)
    return out
