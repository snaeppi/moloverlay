from __future__ import annotations

import heapq
import math
import struct
import tempfile
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain, groupby
from math import isqrt
from os import PathLike, fstat
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np

from moloverlay import _core
from moloverlay._overlay import (
    Scores,
    _check_bool,
    _check_clash_weight,
    _check_combo_weights,
    _check_force_fields,
    _check_iterations,
    _check_opt_param,
    _check_ranking_metric,
    _finish_overlays,
    _overlay_scores,
    _query_data,
    _ranking_values,
    _RankingMetric,
    _start_mode,
    _Starts,
)
from moloverlay._query import ShapeQuery
from moloverlay._rdkit_io import _check_positive_int
from moloverlay._shapeset import ShapeSet
from moloverlay._shapeset_io import decode_names, encode_names

_Fusion = Literal["max", "mean", "rrf"]
_Database = ShapeSet | Iterable[str | PathLike[str]]
_DEFAULT_CHUNK_SIZE = 262_144
_MAX_DB_RANGE = (2**32 - 1) // 32
_RRF_IN_MEMORY_LIMIT = 1_000_000
_RRF_MERGE_FANIN = 64


@dataclass(frozen=True)
class ScreenHit:
    """One ranked result and the source conformer for its representative pose.

    Indices start at zero. The conformer and molecule indices are local to
    the shard. Resident databases use shard index zero and a missing path.
    The shape and color Tanimotos describe the representative pair. The score
    is the fused value used for ranking.
    """

    score: float
    query_index: int
    shard_index: int
    shard_path: Path | None
    conf_index: int
    mol_index: int
    conf_id: int
    name: str | None
    atom_count: int
    shape_tanimoto: float
    color_tanimoto: float
    transform: np.ndarray | None = field(default=None, compare=False, repr=False)
    clash_overlap: float | None = field(default=None, kw_only=True)
    _archive_id: str | None = field(default=None, compare=False, repr=False)
    _record_index: int | None = field(default=None, compare=False, repr=False)

    @property
    def combo(self) -> float:
        return float(np.float32(self.shape_tanimoto) + np.float32(self.color_tanimoto))


@dataclass(frozen=True)
class _Block:
    database: ShapeSet
    shard_index: int
    shard_path: Path | None
    q_rows: slice
    db_rows: slice
    archive_id: str | None = None


@dataclass(frozen=True)
class _SearchConfig:
    opt_param: float = 1.0
    pre_iters: int = 10
    post_iters: int = 30
    start_mode: int = 0
    exclusions: np.ndarray | None = None
    clash_weight: float = 0.0
    color_gradient: bool = False


class _ShardChangedError(ValueError):
    pass


def screen(
    queries: ShapeSet | ShapeQuery,
    database: _Database,
    *,
    top_k: int = 100,
    by: _RankingMetric = "combo",
    per_molecule: bool = True,
    fusion: _Fusion = "max",
    rrf_k: int = 60,
    opt_param: float = 1.0,
    max_preiters: int = 10,
    max_postiters: int = 30,
    starts: _Starts = "inertial",
    clash_weight: float = 0.0,
    color_gradient: bool = False,
    w_shape: float = 1.0,
    w_color: float = 1.0,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    transforms: bool = False,
    mmap: bool = True,
) -> list[ScreenHit]:
    """Rank a resident database or iterable of archive paths.

    Max and mean fuse scores across queries for each conformer. With
    ``per_molecule=True``, only the strongest fused conformer per molecule is
    kept. Its highest scoring query supplies the representative pose.
    RRF ranks the whole library per query after optional molecule reduction
    and sums ``1 / (rrf_k + rank)``. The best rank supplies the pose. Exact RRF
    uses temporary disk space proportional to the number of scored pairs.

    Molecule indices from distinct shards are independent. Ties prefer the
    earlier shard, conformer, and query. Transforms are computed for the final
    hits only. Pass ``mmap=False`` to copy archive arrays into memory instead of memory-mapping.
    """
    return _screen_database(
        queries,
        database,
        top_k=top_k,
        by=by,
        per_molecule=per_molecule,
        fusion=fusion,
        rrf_k=rrf_k,
        opt_param=opt_param,
        max_preiters=max_preiters,
        max_postiters=max_postiters,
        starts=starts,
        clash_weight=clash_weight,
        color_gradient=color_gradient,
        w_shape=w_shape,
        w_color=w_color,
        chunk_size=chunk_size,
        transforms=transforms,
        mmap=mmap,
    )


def _screen_database(
    queries: ShapeSet | ShapeQuery,
    database: _Database,
    *,
    top_k: int = 100,
    by: _RankingMetric = "combo",
    per_molecule: bool = True,
    fusion: _Fusion = "max",
    rrf_k: int = 60,
    opt_param: float = 1.0,
    max_preiters: int = 10,
    max_postiters: int = 30,
    starts: _Starts = "inertial",
    clash_weight: float = 0.0,
    color_gradient: bool = False,
    w_shape: float = 1.0,
    w_color: float = 1.0,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    transforms: bool = False,
    mmap: bool = True,
    expected_archive_ids: Sequence[str] | None = None,
) -> list[ScreenHit]:
    if not isinstance(queries, (ShapeSet, ShapeQuery)):
        raise TypeError("queries must be a ShapeSet or ShapeQuery")
    top_k = _check_positive_int(top_k, "top_k")
    chunk_size = _check_positive_int(chunk_size, "chunk_size")
    opt_param = _check_opt_param(opt_param)
    use_color_grad = _check_bool(color_gradient, "color_gradient")
    pre_iters, post_iters = _check_iterations(max_preiters, max_postiters)
    start_mode = _start_mode(starts)
    query_shapes, exclusions = _query_data(queries)
    clash_penalty = _check_clash_weight(clash_weight, exclusions)
    _check_ranking_metric(by)
    w_shape, w_color = _check_combo_weights(w_shape, w_color)
    if fusion not in ("max", "mean", "rrf"):
        raise ValueError("fusion must be max, mean, or rrf")
    if isinstance(database, (str, PathLike)):
        raise TypeError("pass shard paths in an iterable, for example [path]")
    if fusion == "rrf":
        rrf_k = _check_rrf_k(rrf_k)
    config = _SearchConfig(
        opt_param=opt_param,
        pre_iters=pre_iters,
        post_iters=post_iters,
        start_mode=start_mode,
        exclusions=exclusions,
        clash_weight=clash_penalty,
        color_gradient=use_color_grad,
    )
    capacity = _pair_capacity(True)
    pair_budget = min(chunk_size, capacity)
    width = min(_MAX_DB_RANGE, max(1, pair_budget // len(query_shapes)))
    height = min(len(query_shapes), 2**32 - 1, max(1, pair_budget // width))
    blocks = _score_blocks(query_shapes, database, width, height, config, mmap, expected_archive_ids)
    scored = ((block, scores, _ranking_values(scores, by, w_shape, w_color))
              for block, scores in blocks)

    if fusion == "rrf":
        hits = _rank_rrf(scored, len(query_shapes), per_molecule, top_k, rrf_k)
    else:
        hits = _rank_scores(scored, fusion, len(query_shapes), per_molecule, top_k)
    if transforms:
        return _with_transforms(hits, query_shapes, database, config, mmap)
    return hits


def _ranges(count: int, size: int) -> Iterator[slice]:
    for start in range(0, count, size):
        yield slice(start, min(start + size, count))


def _pair_capacity(scores_only: bool = True) -> int:
    return _core._overlay_pair_capacity(scores_only)


def _check_rrf_k(value: int) -> int:
    parsed = _check_positive_int(value, "rrf_k")
    try:
        as_float = float(parsed)
    except OverflowError as exc:
        raise ValueError("rrf_k must be a finite positive integer") from exc
    if not math.isfinite(as_float):
        raise ValueError("rrf_k must be a finite positive integer")
    return parsed


def _archive_id(fd: int) -> str:
    stamp = fstat(fd)
    return f"{stamp.st_dev}:{stamp.st_ino}:{stamp.st_size}:{stamp.st_mtime_ns}"


def _submit(
    queries: ShapeSet, block: _Block, config: _SearchConfig, *, scores_only: bool,
) -> _core._PendingOverlay:
    q, db = block.q_rows, block.db_rows
    if (
        config.pre_iters == 10
        and config.post_iters == 30
        and config.start_mode == 0
        and config.exclusions is None
        and config.clash_weight == 0.0
        and not config.color_gradient
    ):
        return block.database._gpu._submit_overlay_range(
            queries._gpu, q.start, q.stop - q.start, db.start, db.stop - db.start,
            config.opt_param, scores_only,
        )
    return block.database._gpu._submit_overlay_range(
        queries._gpu, q.start, q.stop - q.start, db.start, db.stop - db.start,
        config.opt_param, scores_only, False,
        config.pre_iters, config.post_iters, config.start_mode, None, 0,
        config.exclusions, config.clash_weight, config.color_gradient,
    )


def _score_blocks(
    queries: ShapeSet,
    database: _Database,
    width: int,
    height: int,
    config: _SearchConfig,
    mmap: bool,
    expected_archive_ids: Sequence[str] | None = None,
) -> Iterator[tuple[_Block, Scores]]:
    def sources():
        if isinstance(database, ShapeSet):
            yield 0, None, database, None
        else:
            for index, path in enumerate(database):
                path = Path(path)
                with path.open("rb") as file:
                    archive_id = _archive_id(file.fileno())
                    if expected_archive_ids is not None and archive_id != expected_archive_ids[index]:
                        raise _ShardChangedError(f"shard changed during screening: {path}")
                    shapes = ShapeSet._load_file(file, mmap=mmap)
                yield index, path, shapes, archive_id

    def submit_blocks():
        for shard_index, path, shapes, archive_id in sources():
            _check_force_fields(queries, shapes)
            for db_rows in _ranges(len(shapes), width):
                for q_rows in _ranges(len(queries), height):
                    block = _Block(shapes, shard_index, path, q_rows, db_rows, archive_id)
                    yield block, _submit(queries, block, config, scores_only=True)

    for block, result in _finish_overlays(submit_blocks()):
        yield block, _overlay_scores(queries, block.database, result, block.q_rows, block.db_rows)


def _hit(
    block: _Block, row: int, query: int, value: float, shape: float, color: float,
    clash: float | None = None,
) -> ScreenHit:
    db = block.database
    mol_index = int(db.mol_index[row])
    return ScreenHit(
        float(value), query, block.shard_index, block.shard_path, row, mol_index,
        int(db.conf_id[row]), db.molecule_names.get(mol_index),
        int(db.offsets[row + 1]) - int(db.offsets[row]), float(shape), float(color),
        clash_overlap=None if clash is None else float(clash),
        _archive_id=block.archive_id,
        _record_index=None if db._record_index is None else int(db._record_index[row]),
    )


def _rank_key(hit: ScreenHit) -> tuple[float, int, int]:
    return -hit.score, hit.shard_index, hit.conf_index


def _top_k_indices(
    values: np.ndarray, k: int, tie_keys: np.ndarray | None = None,
) -> np.ndarray:
    n = len(values)
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.intp)
    if k >= n:
        if tie_keys is None:
            return np.argsort(-values, kind="stable")
        return np.lexsort((tie_keys, -values))
    part = np.argpartition(-values, k - 1)
    threshold = values[part[k - 1]]
    above = np.flatnonzero(values > threshold)
    if len(above) == k:
        sel = above
    else:
        need = k - len(above)
        equal = np.flatnonzero(values == threshold)
        if tie_keys is None:
            chosen = equal[:need]
        elif len(equal) > need:
            eq_part = np.argpartition(tie_keys[equal], need - 1)[:need]
            chosen = equal[eq_part]
        else:
            chosen = equal
        sel = np.concatenate((above, chosen))
    if tie_keys is None:
        sel.sort()
        return sel[np.argsort(-values[sel], kind="stable")]
    return sel[np.lexsort((tie_keys[sel], -values[sel]))]


def _entity_mapping(mol_index: np.ndarray) -> tuple[np.ndarray | None, int, bool]:
    n = len(mol_index)
    if n == 1 or bool(np.all(mol_index[1:] > mol_index[:-1])):
        return None, n, True
    if bool(np.all(mol_index[1:] >= mol_index[:-1])):
        changes = np.empty(n, dtype=np.int32)
        changes[0] = 0
        changes[1:] = mol_index[1:] != mol_index[:-1]
        groups = np.cumsum(changes, dtype=np.int32)
        return groups, int(groups[-1]) + 1, True
    unique_mols, inv = np.unique(mol_index, return_inverse=True)
    return np.ascontiguousarray(inv, dtype=np.int32), len(unique_mols), False


def _rank_scores(
    scored: Iterator[tuple[_Block, Scores, np.ndarray]],
    fusion: Literal["max", "mean"],
    query_count: int,
    per_molecule: bool,
    top_k: int,
) -> list[ScreenHit]:
    hits: list[ScreenHit] = []
    for _, group in groupby(scored, key=lambda item: (item[0].shard_index, item[0].db_rows.start)):
        block, scores, values = next(group)
        columns = np.arange(values.shape[1])
        best = values.argmax(axis=0)
        metric = values[best, columns]
        shape = scores.shape_tanimoto[best, columns]
        color = scores.color_tanimoto[best, columns]
        clash = None if scores.clash_overlap is None else scores.clash_overlap[best, columns]
        query = best + block.q_rows.start
        total = values.sum(axis=0, dtype=np.float64) if fusion == "mean" else None
        for block, scores, values in group:
            best = values.argmax(axis=0)
            better = values[best, columns] > metric
            selected = best[better], columns[better]
            metric[better] = values[selected]
            shape[better] = scores.shape_tanimoto[selected]
            color[better] = scores.color_tanimoto[selected]
            if clash is not None:
                assert scores.clash_overlap is not None
                clash[better] = scores.clash_overlap[selected]
            query[better] = best[better] + block.q_rows.start
            if total is not None:
                total += values.sum(axis=0, dtype=np.float64)
        if total is not None:
            metric = total / query_count

        if per_molecule:
            groups, n_groups, ordered = _entity_mapping(block.database.mol_index[block.db_rows])
            if groups is None:
                selected_rows = _top_k_indices(metric, top_k)
            else:
                best_rows = _core.argmax_by_group(np.ascontiguousarray(metric[None, :]), groups, n_groups)[0]
                if not ordered:
                    best_rows.sort()
                selected_rows = best_rows[_top_k_indices(metric[best_rows], top_k)]
        else:
            selected_rows = _top_k_indices(metric, top_k)

        candidates = [
            _hit(block, int(row) + block.db_rows.start, int(query[row]), metric[row],
                 shape[row], color[row], None if clash is None else clash[row])
            for row in selected_rows
        ]
        if per_molecule:
            unique = {}
            for hit in sorted(hits + candidates, key=_rank_key):
                unique.setdefault((hit.shard_index, hit.mol_index), hit)
            hits = list(unique.values())[:top_k]
        else:
            hits = sorted(hits + candidates, key=_rank_key)[:top_k]
    return hits


@dataclass(frozen=True)
class _RrfShard:
    shard_index: int
    shard_path: Path | None
    archive_id: str | None
    gconf_start: int
    n_db: int
    names_offset: int
    names_length: int


_RRF_CHUNK_HEADER = struct.Struct("<BQq")


class _QuerySpool:
    def __init__(self, directory: Path, max_open: int = 64) -> None:
        self._dir = directory
        self._max_open = max_open
        self._open: OrderedDict[int, BinaryIO] = OrderedDict()
        self.has_merge = False

    def write(self, query_index: int, is_merge: int, count: int, ent_start: int, payload: bytes) -> None:
        if is_merge:
            self.has_merge = True
        fh = self._open.get(query_index)
        if fh is None:
            if len(self._open) >= self._max_open:
                _, evicted = self._open.popitem(last=False)
                evicted.close()
            fh = (self._dir / f"q_{query_index}.bin").open("ab")
            self._open[query_index] = fh
        else:
            self._open.move_to_end(query_index)
        fh.write(_RRF_CHUNK_HEADER.pack(is_merge, count, ent_start))
        fh.write(payload)

    def close(self) -> None:
        while self._open:
            _, fh = self._open.popitem(last=False)
            fh.close()


def _rank_rrf(
    scored: Iterator[tuple[_Block, Scores, np.ndarray]],
    query_count: int,
    per_molecule: bool,
    top_k: int,
    rrf_k: int,
) -> list[ScreenHit]:
    shard_infos: list[_RrfShard] = []
    metric_dtype: np.dtype | None = None
    row_dtype: np.dtype | None = None
    merge_dtype: np.dtype | None = None
    meta_dtype = np.dtype([
        ("mol_index", "<i4"),
        ("conf_id", "<i4"),
        ("atoms", "<i4"),
        ("record_index", "<i8"),
    ])
    has_clash: bool | None = None
    gconf_cursor = 0
    entity_total = 0

    with tempfile.TemporaryDirectory(prefix="moloverlay-rank-") as tmp:
        tmp_dir = Path(tmp)
        spool = _QuerySpool(tmp_dir)
        try:
            with (
                (tmp_dir / "meta.bin").open("w+b") as meta_file,
                (tmp_dir / "names.bin").open("w+b") as names_file,
            ):
                for shard_index, shard_blocks in groupby(scored, key=lambda item: item[0].shard_index):
                    first_block, first_scores, first_values = next(shard_blocks)
                    db = first_block.database
                    n_db = len(db)
                    if metric_dtype is None:
                        metric_dtype = first_values.dtype
                        has_clash = first_scores.clash_overlap is not None
                        fields = [
                            ("metric", metric_dtype),
                            ("gconf", "<i8"),
                            ("shape", "<f4"),
                            ("color", "<f4"),
                        ]
                        if has_clash:
                            fields.append(("clash", "<f4"))
                        row_dtype = np.dtype(fields)
                        merge_dtype = np.dtype([("entity", "<i8")] + fields)
                    assert row_dtype is not None and merge_dtype is not None and has_clash is not None

                    if per_molecule:
                        shard_groups, n_entities, shard_ordered = _entity_mapping(db.mol_index)
                    else:
                        shard_groups, n_entities, shard_ordered = None, n_db, True

                    rec_arr = None if db._record_index is None else db._record_index.astype("<i8", copy=False)
                    meta_buf = np.empty(min(n_db, _DEFAULT_CHUNK_SIZE), dtype=meta_dtype)
                    for start in range(0, n_db, _DEFAULT_CHUNK_SIZE):
                        stop = min(start + _DEFAULT_CHUNK_SIZE, n_db)
                        chunk_meta = meta_buf[: stop - start]
                        chunk_meta["mol_index"] = db.mol_index[start:stop]
                        chunk_meta["conf_id"] = db.conf_id[start:stop]
                        chunk_meta["atoms"] = db.offsets[start + 1 : stop + 1] - db.offsets[start:stop]
                        chunk_meta["record_index"] = -2 if rec_arr is None else rec_arr[start:stop]
                        meta_file.write(chunk_meta.tobytes())

                    names_offset = names_file.tell()
                    names_length = 0
                    if db.molecule_names:
                        encoded = encode_names(db.molecule_names).tobytes()
                        names_file.write(encoded)
                        names_length = len(encoded)

                    for block, scores, values in chain(
                        [(first_block, first_scores, first_values)], shard_blocks
                    ):
                        q_slice = block.q_rows
                        db_slice = block.db_rows
                        q0 = q_slice.start
                        if shard_groups is None:
                            n_cols = db_slice.stop - db_slice.start
                            d_buf = np.empty(n_cols, dtype=row_dtype)
                            gconfs = np.int64(gconf_cursor) + np.arange(db_slice.start, db_slice.stop, dtype=np.int64)
                            for qi in range(values.shape[0]):
                                d_buf["metric"] = values[qi]
                                d_buf["gconf"] = gconfs
                                d_buf["shape"] = scores.shape_tanimoto[qi]
                                d_buf["color"] = scores.color_tanimoto[qi]
                                if has_clash:
                                    assert scores.clash_overlap is not None
                                    d_buf["clash"] = scores.clash_overlap[qi]
                                spool.write(q0 + qi, 0, n_cols, entity_total + db_slice.start, d_buf.tobytes())
                            continue

                        block_groups = shard_groups[db_slice]
                        if shard_ordered:
                            base = int(block_groups[0])
                            local_groups = block_groups - base
                            n_local = int(local_groups[-1]) + 1
                            local_best = _core.argmax_by_group(
                                np.ascontiguousarray(values), local_groups, n_local
                            )
                            overlap_first = db_slice.start > 0 and int(shard_groups[db_slice.start - 1]) == base
                            d_count = n_local - (1 if overlap_first else 0)
                            d_buf = np.empty(d_count, dtype=row_dtype) if d_count > 0 else None
                            m_buf = np.empty(1, dtype=merge_dtype) if overlap_first else None
                            for qi in range(values.shape[0]):
                                cols = local_best[qi]
                                gconfs = _global_ids(gconf_cursor + db_slice.start, cols)
                                metrics_q = values[qi, cols]
                                shapes_q = scores.shape_tanimoto[qi, cols]
                                colors_q = scores.color_tanimoto[qi, cols]
                                clashes_q = None
                                if has_clash:
                                    assert scores.clash_overlap is not None
                                    clashes_q = scores.clash_overlap[qi, cols]
                                if overlap_first:
                                    assert m_buf is not None
                                    m_buf["entity"][0] = entity_total + base
                                    m_buf["metric"][0] = metrics_q[0]
                                    m_buf["gconf"][0] = gconfs[0]
                                    m_buf["shape"][0] = shapes_q[0]
                                    m_buf["color"][0] = colors_q[0]
                                    if clashes_q is not None:
                                        m_buf["clash"][0] = clashes_q[0]
                                    spool.write(q0 + qi, 1, 1, 0, m_buf.tobytes())
                                    if d_buf is not None:
                                        d_buf["metric"] = metrics_q[1:]
                                        d_buf["gconf"] = gconfs[1:]
                                        d_buf["shape"] = shapes_q[1:]
                                        d_buf["color"] = colors_q[1:]
                                        if clashes_q is not None:
                                            d_buf["clash"] = clashes_q[1:]
                                        spool.write(q0 + qi, 0, d_count, entity_total + base + 1, d_buf.tobytes())
                                else:
                                    assert d_buf is not None
                                    d_buf["metric"] = metrics_q
                                    d_buf["gconf"] = gconfs
                                    d_buf["shape"] = shapes_q
                                    d_buf["color"] = colors_q
                                    if clashes_q is not None:
                                        d_buf["clash"] = clashes_q
                                    spool.write(q0 + qi, 0, d_count, entity_total + base, d_buf.tobytes())
                        else:
                            target_entities, inv = np.unique(block_groups, return_inverse=True)
                            local_groups = np.ascontiguousarray(inv, dtype=np.int32)
                            n_local = len(target_entities)
                            local_best = _core.argmax_by_group(
                                np.ascontiguousarray(values), local_groups, n_local
                            )
                            m_buf = np.empty(n_local, dtype=merge_dtype)
                            m_buf["entity"] = _global_ids(entity_total, target_entities)
                            for qi in range(values.shape[0]):
                                cols = local_best[qi]
                                m_buf["metric"] = values[qi, cols]
                                m_buf["gconf"] = _global_ids(gconf_cursor + db_slice.start, cols)
                                m_buf["shape"] = scores.shape_tanimoto[qi, cols]
                                m_buf["color"] = scores.color_tanimoto[qi, cols]
                                if has_clash:
                                    assert scores.clash_overlap is not None
                                    m_buf["clash"] = scores.clash_overlap[qi, cols]
                                spool.write(q0 + qi, 1, n_local, 0, m_buf.tobytes())

                    shard_infos.append(_RrfShard(
                        shard_index=shard_index,
                        shard_path=first_block.shard_path,
                        archive_id=first_block.archive_id,
                        gconf_start=gconf_cursor,
                        n_db=n_db,
                        names_offset=names_offset,
                        names_length=names_length,
                    ))
                    gconf_cursor += n_db
                    entity_total += n_entities
                    del shard_groups, rec_arr

                spool.close()
                if not shard_infos or entity_total == 0:
                    return []
                assert row_dtype is not None and merge_dtype is not None and has_clash is not None

                if entity_total > _RRF_IN_MEMORY_LIMIT:
                    winner_rows = _rank_rrf_external(
                        tmp_dir,
                        query_count,
                        entity_total,
                        spool.has_merge,
                        top_k,
                        rrf_k,
                        row_dtype,
                        merge_dtype,
                        has_clash,
                    )
                    return _materialize_rrf_hits(
                        winner_rows, shard_infos, meta_file, meta_dtype, names_file
                    )

                q_buf = np.empty(entity_total, dtype=row_dtype)
                q_seen = np.empty(entity_total, dtype=bool)
                ranks = np.empty(entity_total, dtype=np.int64)
                rank_seq = np.arange(1, entity_total + 1, dtype=np.int64)
                rrf_sum = np.zeros(entity_total, dtype=np.float64)
                rrf_comp = np.zeros(entity_total, dtype=np.float64)
                best_rank = np.full(entity_total, entity_total + 1, dtype=np.int64)
                best_query = np.zeros(entity_total, dtype=np.int32)
                best_gconf = np.zeros(entity_total, dtype=np.int64)
                best_shape = np.zeros(entity_total, dtype=np.float32)
                best_color = np.zeros(entity_total, dtype=np.float32)
                best_clash = np.zeros(entity_total, dtype=np.float32) if has_clash else None
                row_names = row_dtype.names
                assert row_names is not None

                for q in range(query_count):
                    if per_molecule:
                        q_seen.fill(False)
                    q_path = tmp_dir / f"q_{q}.bin"
                    if q_path.exists():
                        with q_path.open("rb") as qf:
                            while True:
                                hdr = qf.read(_RRF_CHUNK_HEADER.size)
                                if not hdr:
                                    break
                                is_merge, cnt, ent_start = _RRF_CHUNK_HEADER.unpack(hdr)
                                dtype = row_dtype if is_merge == 0 else merge_dtype
                                raw = qf.read(cnt * dtype.itemsize)
                                if len(raw) != cnt * dtype.itemsize:
                                    raise EOFError("truncated RRF chunk")
                                part = np.frombuffer(raw, dtype=dtype)
                                if is_merge == 0:
                                    q_buf[ent_start : ent_start + cnt] = part
                                    if per_molecule:
                                        q_seen[ent_start : ent_start + cnt] = True
                                else:
                                    ents = part["entity"]
                                    better_merge = (~q_seen[ents]) | (part["metric"] > q_buf["metric"][ents])
                                    if np.any(better_merge):
                                        sel_ents = ents[better_merge]
                                        for fname in row_names:
                                            q_buf[fname][sel_ents] = part[fname][better_merge]
                                        q_seen[sel_ents] = True
                        q_path.unlink(missing_ok=True)

                    m_q = q_buf["metric"]
                    g_q = q_buf["gconf"]
                    order = (
                        np.lexsort((g_q, -m_q))
                        if per_molecule
                        else np.argsort(-m_q, kind="stable")
                    )
                    ranks[order] = rank_seq
                    x = 1.0 / (float(rrf_k) + ranks)
                    t = rrf_sum + x
                    v = t - rrf_sum
                    rrf_comp += (rrf_sum - (t - v)) + (x - v)
                    rrf_sum = t

                    better = ranks < best_rank
                    best_rank[better] = ranks[better]
                    best_query[better] = q
                    best_gconf[better] = g_q[better]
                    best_shape[better] = q_buf["shape"][better]
                    best_color[better] = q_buf["color"][better]
                    if best_clash is not None:
                        best_clash[better] = q_buf["clash"][better]

                rrf_score = rrf_sum + rrf_comp
                winners = _top_k_indices(rrf_score, top_k, tie_keys=best_gconf)
                winner_rows = [
                    (
                        float(rrf_score[idx]),
                        int(best_query[idx]),
                        int(best_gconf[idx]),
                        float(best_shape[idx]),
                        float(best_color[idx]),
                        None if best_clash is None else float(best_clash[idx]),
                    )
                    for idx in winners
                ]
                return _materialize_rrf_hits(
                    winner_rows, shard_infos, meta_file, meta_dtype, names_file
                )
        finally:
            spool.close()


def _global_ids(offset: int, local: np.ndarray) -> np.ndarray:
    return np.int64(offset) + local.astype(np.int64)


def _materialize_rrf_hits(
    winner_rows: list[tuple[float, int, int, float, float, float | None]],
    shard_infos: list[_RrfShard],
    meta_file: BinaryIO,
    meta_dtype: np.dtype,
    names_file: BinaryIO,
) -> list[ScreenHit]:
    if not winner_rows:
        return []
    shard_starts = np.array([info.gconf_start for info in shard_infos], dtype=np.int64)
    by_shard: dict[int, list[tuple[int, float, int, int, float, float, float | None]]] = defaultdict(list)
    for out_pos, (score, query_idx, gconf, shape_val, color_val, clash_val) in enumerate(winner_rows):
        s_pos = int(np.searchsorted(shard_starts, gconf, side="right")) - 1
        by_shard[s_pos].append((out_pos, score, query_idx, gconf, shape_val, color_val, clash_val))

    hits: list[ScreenHit | None] = [None] * len(winner_rows)
    for s_pos, entries in by_shard.items():
        info = shard_infos[s_pos]
        shard_names: dict[int, str] = {}
        if info.names_length:
            names_file.seek(info.names_offset)
            raw_names = np.frombuffer(names_file.read(info.names_length), dtype=np.uint8)
            shard_names = decode_names(raw_names)
        for out_pos, score, query_idx, gconf, shape_val, color_val, clash_val in entries:
            meta_file.seek(gconf * meta_dtype.itemsize)
            [meta] = np.fromfile(meta_file, dtype=meta_dtype, count=1)
            mol_i = int(meta["mol_index"])
            rec_idx = int(meta["record_index"])
            hits[out_pos] = ScreenHit(
                score,
                query_idx,
                info.shard_index,
                info.shard_path,
                gconf - info.gconf_start,
                mol_i,
                int(meta["conf_id"]),
                shard_names.get(mol_i),
                int(meta["atoms"]),
                shape_val,
                color_val,
                clash_overlap=clash_val,
                _archive_id=info.archive_id,
                _record_index=None if rec_idx < -1 else rec_idx,
            )
        shard_names = {}
    return [hit for hit in hits if hit is not None]


def _iter_query_merge_slices(
    q_path: Path,
    row_dtype: np.dtype,
    merge_dtype: np.dtype,
    row_names: tuple[str, ...],
    max_rows: int,
) -> Iterator[np.ndarray]:
    if not q_path.exists():
        return
    with q_path.open("rb") as qf:
        while True:
            hdr = qf.read(_RRF_CHUNK_HEADER.size)
            if not hdr:
                break
            is_merge, cnt, ent_start = _RRF_CHUNK_HEADER.unpack(hdr)
            dtype = row_dtype if is_merge == 0 else merge_dtype
            remaining = cnt
            cur_ent = ent_start
            while remaining > 0:
                take = min(remaining, max_rows)
                raw = qf.read(take * dtype.itemsize)
                if len(raw) != take * dtype.itemsize:
                    raise EOFError("truncated RRF chunk")
                part = np.frombuffer(raw, dtype=dtype)
                if is_merge == 0:
                    buf = np.empty(take, dtype=merge_dtype)
                    buf["entity"] = np.arange(cur_ent, cur_ent + take, dtype=np.int64)
                    for fname in row_names:
                        buf[fname] = part[fname]
                    cur_ent += take
                    yield buf
                else:
                    yield part.copy()
                remaining -= take


def _run_keys(chunk: np.ndarray, key_mode: str) -> tuple:
    if key_mode == "entity_metric_gconf":
        return (
            chunk["entity"].tolist(),
            (-chunk["metric"].astype(np.float64)).tolist(),
            chunk["gconf"].tolist(),
        )
    if key_mode == "metric_gconf":
        return (
            (-chunk["metric"].astype(np.float64)).tolist(),
            chunk["gconf"].tolist(),
        )
    return (chunk["entity"].tolist(),)


def _merge_sorted_runs(
    paths: list[Path],
    dtype: np.dtype,
    key_mode: str,
    run_size: int,
    tmp_dir: Path,
    prefix: str,
    fanin: int,
    *,
    dedup_entity: bool = False,
) -> Iterator[np.ndarray]:
    if not paths:
        return
    pass_idx = 0
    try:
        while len(paths) > fanin:
            next_paths: list[Path] = []
            for batch_idx, offset in enumerate(range(0, len(paths), fanin)):
                group = paths[offset : offset + fanin]
                out_path = tmp_dir / f"{prefix}_p{pass_idx}_{batch_idx}.bin"
                with out_path.open("wb") as out_f:
                    for chunk in _merge_sorted_runs(
                        group, dtype, key_mode, run_size, tmp_dir,
                        f"{prefix}_s{pass_idx}_{batch_idx}", fanin, dedup_entity=dedup_entity,
                    ):
                        out_f.write(chunk.tobytes())
                next_paths.append(out_path)
            paths = next_paths
            pass_idx += 1

        if len(paths) == 1:
            last_entity: int | None = None
            single_path = paths[0]
            try:
                with single_path.open("rb") as fh:
                    while True:
                        chunk = np.fromfile(fh, dtype=dtype, count=run_size)
                        if len(chunk) == 0:
                            break
                        if dedup_entity:
                            keep = np.empty(len(chunk), dtype=bool)
                            keep[0] = last_entity is None or int(chunk["entity"][0]) != last_entity
                            keep[1:] = chunk["entity"][1:] != chunk["entity"][:-1]
                            last_entity = int(chunk["entity"][-1])
                            chunk = chunk[keep]
                        if len(chunk) > 0:
                            yield chunk
            finally:
                single_path.unlink(missing_ok=True)
            return

        k = len(paths)
        chunk_rows = max(1, run_size // k)
        readers = [p.open("rb") for p in paths]
        bufs: list[np.ndarray] = []
        keys_list: list[tuple] = []
        positions = [0] * k
        heap: list[tuple] = []
        out_buf = np.empty(run_size, dtype=dtype)
        out_n = 0
        last_entity = None
        try:
            for r_idx, rf in enumerate(readers):
                c = np.fromfile(rf, dtype=dtype, count=chunk_rows)
                bufs.append(c)
                if len(c) > 0:
                    rk = _run_keys(c, key_mode)
                    keys_list.append(rk)
                    sort_key = tuple(col[0] for col in rk)
                    heapq.heappush(heap, (sort_key, r_idx))
                else:
                    keys_list.append(())

            while heap:
                _, r_idx = heapq.heappop(heap)
                idx = positions[r_idx]
                rk = keys_list[r_idx]
                if dedup_entity:
                    ent = rk[0][idx]
                    if last_entity is None or ent != last_entity:
                        last_entity = ent
                        out_buf[out_n] = bufs[r_idx][idx]
                        out_n += 1
                else:
                    out_buf[out_n] = bufs[r_idx][idx]
                    out_n += 1

                next_idx = idx + 1
                positions[r_idx] = next_idx
                if next_idx >= len(bufs[r_idx]):
                    c = np.fromfile(readers[r_idx], dtype=dtype, count=chunk_rows)
                    bufs[r_idx] = c
                    positions[r_idx] = 0
                    if len(c) > 0:
                        rk = _run_keys(c, key_mode)
                        keys_list[r_idx] = rk
                        sort_key = tuple(col[0] for col in rk)
                        heapq.heappush(heap, (sort_key, r_idx))
                    else:
                        keys_list[r_idx] = ()
                else:
                    sort_key = tuple(col[next_idx] for col in rk)
                    heapq.heappush(heap, (sort_key, r_idx))

                if out_n == run_size:
                    yield out_buf.copy()
                    out_n = 0
            if out_n > 0:
                yield out_buf[:out_n].copy()
        finally:
            for rf in readers:
                rf.close()
            for p in paths:
                p.unlink(missing_ok=True)
    finally:
        for p in paths:
            p.unlink(missing_ok=True)


def _rank_rrf_external(
    tmp_dir: Path,
    query_count: int,
    entity_total: int,
    has_merge: bool,
    top_k: int,
    rrf_k: int,
    row_dtype: np.dtype,
    merge_dtype: np.dtype,
    has_clash: bool,
) -> list[tuple[float, int, int, float, float, float | None]]:
    run_size = max(1, _RRF_IN_MEMORY_LIMIT)
    fanin = max(2, _RRF_MERGE_FANIN)
    row_names = row_dtype.names
    assert row_names is not None
    ranked_fields = [
        ("entity", "<i8"),
        ("rank", "<i8"),
        ("gconf", "<i8"),
        ("shape", "<f4"),
        ("color", "<f4"),
    ]
    if has_clash:
        ranked_fields.append(("clash", "<f4"))
    ranked_dtype = np.dtype(ranked_fields)
    ranked_paths: list[Path] = []

    try:
        for q in range(query_count):
            q_path = tmp_dir / f"q_{q}.bin"
            sr_runs: list[Path] = []
            ed_runs: list[Path] = []
            buf = np.empty(run_size, dtype=merge_dtype)
            buf_n = 0

            def flush_raw_run() -> None:
                nonlocal buf_n
                if buf_n == 0:
                    return
                sub = buf[:buf_n]
                if has_merge:
                    order = np.lexsort((sub["gconf"], -sub["metric"], sub["entity"]))
                    ordered = sub[order]
                    keep = np.empty(len(ordered), dtype=bool)
                    keep[0] = True
                    keep[1:] = ordered["entity"][1:] != ordered["entity"][:-1]
                    ed_path = tmp_dir / f"q_{q}_ed_{len(ed_runs)}.bin"
                    ed_path.write_bytes(ordered[keep].tobytes())
                    ed_runs.append(ed_path)
                else:
                    order = np.lexsort((sub["gconf"], -sub["metric"]))
                    sr_path = tmp_dir / f"q_{q}_sr_{len(sr_runs)}.bin"
                    sr_path.write_bytes(sub[order].tobytes())
                    sr_runs.append(sr_path)
                buf_n = 0

            try:
                for chunk in _iter_query_merge_slices(q_path, row_dtype, merge_dtype, row_names, run_size):
                    pos = 0
                    while pos < len(chunk):
                        take = min(run_size - buf_n, len(chunk) - pos)
                        buf[buf_n : buf_n + take] = chunk[pos : pos + take]
                        buf_n += take
                        pos += take
                        if buf_n == run_size:
                            flush_raw_run()
                flush_raw_run()
            finally:
                q_path.unlink(missing_ok=True)

            if has_merge:
                sbuf = np.empty(run_size, dtype=merge_dtype)
                sbuf_n = 0

                def flush_sorted_run() -> None:
                    nonlocal sbuf_n
                    if sbuf_n == 0:
                        return
                    sub = sbuf[:sbuf_n]
                    order = np.lexsort((sub["gconf"], -sub["metric"]))
                    sr_path = tmp_dir / f"q_{q}_sr_{len(sr_runs)}.bin"
                    sr_path.write_bytes(sub[order].tobytes())
                    sr_runs.append(sr_path)
                    sbuf_n = 0

                for chunk in _merge_sorted_runs(
                    ed_runs, merge_dtype, "entity_metric_gconf", run_size, tmp_dir,
                    f"q_{q}_edm", fanin, dedup_entity=True,
                ):
                    pos = 0
                    while pos < len(chunk):
                        take = min(run_size - sbuf_n, len(chunk) - pos)
                        sbuf[sbuf_n : sbuf_n + take] = chunk[pos : pos + take]
                        sbuf_n += take
                        pos += take
                        if sbuf_n == run_size:
                            flush_sorted_run()
                flush_sorted_run()

            er_runs: list[Path] = []
            rank_cursor = 1
            for chunk in _merge_sorted_runs(
                sr_runs, merge_dtype, "metric_gconf", run_size, tmp_dir, f"q_{q}_srm", fanin
            ):
                n_chunk = len(chunk)
                rbuf = np.empty(n_chunk, dtype=ranked_dtype)
                rbuf["entity"] = chunk["entity"]
                rbuf["rank"] = np.arange(rank_cursor, rank_cursor + n_chunk, dtype=np.int64)
                rbuf["gconf"] = chunk["gconf"]
                rbuf["shape"] = chunk["shape"]
                rbuf["color"] = chunk["color"]
                if has_clash:
                    rbuf["clash"] = chunk["clash"]
                rank_cursor += n_chunk
                rbuf = rbuf[np.argsort(rbuf["entity"], kind="mergesort")]
                er_path = tmp_dir / f"q_{q}_er_{len(er_runs)}.bin"
                er_path.write_bytes(rbuf.tobytes())
                er_runs.append(er_path)

            ranked_path = tmp_dir / f"q_{q}_ranked.bin"
            if len(er_runs) == 1:
                er_runs[0].replace(ranked_path)
            else:
                with ranked_path.open("wb") as out_f:
                    for chunk in _merge_sorted_runs(
                        er_runs, ranked_dtype, "entity", run_size, tmp_dir, f"q_{q}_erm", fanin
                    ):
                        out_f.write(chunk.tobytes())
            ranked_paths.append(ranked_path)

        window = min(entity_total, run_size, 65_536)
        handles: OrderedDict[int, BinaryIO] = OrderedDict()

        def open_ranked(q_idx: int) -> BinaryIO:
            fh = handles.get(q_idx)
            if fh is not None:
                handles.move_to_end(q_idx)
                return fh
            if len(handles) >= fanin:
                _, evicted = handles.popitem(last=False)
                evicted.close()
            fh = ranked_paths[q_idx].open("rb")
            handles[q_idx] = fh
            return fh

        candidates: list[tuple[float, int, int, float, float, float | None]] = []
        try:
            for e0 in range(0, entity_total, window):
                w = min(window, entity_total - e0)
                rrf_sum = np.zeros(w, dtype=np.float64)
                rrf_comp = np.zeros(w, dtype=np.float64)
                best_rank = np.full(w, entity_total + 1, dtype=np.int64)
                best_query = np.zeros(w, dtype=np.int32)
                best_gconf = np.zeros(w, dtype=np.int64)
                best_shape = np.zeros(w, dtype=np.float32)
                best_color = np.zeros(w, dtype=np.float32)
                best_clash = np.zeros(w, dtype=np.float32) if has_clash else None

                for q in range(query_count):
                    rf = open_ranked(q)
                    rf.seek(e0 * ranked_dtype.itemsize)
                    part = np.fromfile(rf, dtype=ranked_dtype, count=w)
                    if len(part) != w:
                        raise EOFError("truncated ranked RRF partition")
                    ranks = part["rank"]
                    x = 1.0 / (float(rrf_k) + ranks)
                    t = rrf_sum + x
                    v = t - rrf_sum
                    rrf_comp += (rrf_sum - (t - v)) + (x - v)
                    rrf_sum = t

                    better = ranks < best_rank
                    best_rank[better] = ranks[better]
                    best_query[better] = q
                    best_gconf[better] = part["gconf"][better]
                    best_shape[better] = part["shape"][better]
                    best_color[better] = part["color"][better]
                    if best_clash is not None:
                        best_clash[better] = part["clash"][better]

                rrf_score = rrf_sum + rrf_comp
                sel = _top_k_indices(rrf_score, min(top_k, w), tie_keys=best_gconf)
                for idx in sel:
                    candidates.append((
                        float(rrf_score[idx]),
                        int(best_query[idx]),
                        int(best_gconf[idx]),
                        float(best_shape[idx]),
                        float(best_color[idx]),
                        None if best_clash is None else float(best_clash[idx]),
                    ))
                if len(candidates) > top_k:
                    candidates.sort(key=lambda item: (-item[0], item[2]))
                    del candidates[top_k:]
        finally:
            while handles:
                _, fh = handles.popitem(last=False)
                fh.close()
        candidates.sort(key=lambda item: (-item[0], item[2]))
        return candidates[:top_k]
    finally:
        for p in ranked_paths:
            p.unlink(missing_ok=True)


def _with_transforms(
    hits: list[ScreenHit], queries: ShapeSet, database: _Database, config: _SearchConfig, mmap: bool,
) -> list[ScreenHit]:
    if not hits:
        return hits
    width = min(_MAX_DB_RANGE, _pair_capacity(False))
    for _, shard_hits in groupby(
        sorted(enumerate(hits), key=lambda item: (item[1].shard_index, item[1].query_index)),
        key=lambda item: item[1].shard_index,
    ):
        positions = list(shard_hits)
        path = positions[0][1].shard_path
        if isinstance(database, ShapeSet):
            source = database
        else:
            assert path is not None
            with path.open("rb") as file:
                if _archive_id(file.fileno()) != positions[0][1]._archive_id:
                    raise _ShardChangedError(f"shard changed during screening: {path}")
                source = ShapeSet._load_file(file, mmap=mmap)
        for query, by_query in groupby(positions, key=lambda item: item[1].query_index):
            rows = list(by_query)
            for chunk in _ranges(len(rows), width):
                selected = rows[chunk]
                fits = source[[hit.conf_index for _, hit in selected]]
                block = _Block(fits, 0, None, slice(query, query + 1), slice(0, len(fits)))
                result = _submit(queries, block, config, scores_only=False).result()
                for (index, hit), transform in zip(selected, result[4][0]):
                    hits[index] = replace(hit, transform=transform.copy())
    return hits


def all_vs_all(
    database: ShapeSet,
    *,
    by: _RankingMetric = "combo",
    block_size: int = 128,
    opt_param: float = 1.0,
) -> Iterator[tuple[slice, slice, np.ndarray]]:
    """Yield query slice, fit slice, and a rectangular similarity block.

    Both axes index conformers. Blocks include self-pairs and are directed
    from query to fit. No transforms or dense library-wide matrix are built.
    """
    block_size = _check_positive_int(block_size, "block_size")
    opt_param = _check_opt_param(opt_param)
    _check_ranking_metric(by)
    config = _SearchConfig(opt_param=opt_param)
    side = min(block_size, isqrt(_pair_capacity(True)), _MAX_DB_RANGE)

    def submit_blocks():
        for q_rows in _ranges(len(database), side):
            for db_rows in _ranges(len(database), side):
                block = _Block(database, 0, None, q_rows, db_rows)
                yield block, _submit(database, block, config, scores_only=True)

    for block, result in _finish_overlays(submit_blocks()):
        scores = _overlay_scores(database, database, result, block.q_rows, block.db_rows)
        yield block.q_rows, block.db_rows, _ranking_values(scores, by)


def knn(
    database: ShapeSet,
    k: int,
    *,
    by: _RankingMetric = "combo",
    block_size: int = 128,
    opt_param: float = 1.0,
) -> Iterator[tuple[slice, np.ndarray, np.ndarray]]:
    """Yield query slice, neighbor indices, and scores in descending order.

    Exclude each query's own conformer. Return at most ``len(database) - 1``
    neighbors per row, breaking score ties by conformer index.
    """
    k = min(_check_positive_int(k, "k"), len(database) - 1)
    if k == 0:
        _check_ranking_metric(by)
        _check_positive_int(block_size, "block_size")
        _check_opt_param(opt_param)
        yield (
            slice(0, len(database)),
            np.empty((len(database), 0), dtype=np.intp),
            np.empty((len(database), 0), dtype=np.float32),
        )
        return
    blocks = all_vs_all(database, by=by, block_size=block_size, opt_param=opt_param)
    for _, group in groupby(blocks, key=lambda block: block[0].start):
        for step, (q_rows, db_rows, scores) in enumerate(group):
            count = q_rows.stop - q_rows.start
            if step == 0:
                indices = np.empty((count, 0), dtype=np.intp)
                best = np.empty((count, 0), dtype=scores.dtype)
            cols = np.arange(db_rows.start, db_rows.stop)
            rows = np.arange(q_rows.start, q_rows.stop)
            block_indices = np.broadcast_to(cols, scores.shape)
            rank = np.where(rows[:, None] == cols, -np.inf, scores)
            candidates = np.concatenate((indices, block_indices), axis=1)
            values = np.concatenate((best, rank), axis=1)
            n_cols = values.shape[1]
            if n_cols <= k:
                order = np.lexsort((candidates, -values))
            else:
                part = np.argpartition(-values, k - 1, axis=1)
                thresholds = np.take_along_axis(values, part[:, k - 1 : k], axis=1)
                no_tie = np.sum(values >= thresholds, axis=1) == k
                order = np.empty((count, k), dtype=np.intp)
                if np.any(no_tie):
                    top_part = part[no_tie, :k]
                    sub_vals = np.take_along_axis(values[no_tie], top_part, axis=1)
                    sub_cands = np.take_along_axis(candidates[no_tie], top_part, axis=1)
                    sub_order = np.lexsort((sub_cands, -sub_vals))
                    order[no_tie] = np.take_along_axis(top_part, sub_order, axis=1)
                for row_idx in np.flatnonzero(~no_tie):
                    order[row_idx] = _top_k_indices(
                        values[row_idx], k, tie_keys=candidates[row_idx]
                    )
            indices = np.take_along_axis(candidates, order, axis=1)
            best = np.take_along_axis(values, order, axis=1)
        yield q_rows, indices, best
