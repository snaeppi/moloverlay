from __future__ import annotations

import sqlite3
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from itertools import groupby
from math import isqrt
from os import PathLike, fstat
from pathlib import Path
from typing import Literal

import numpy as np

from metalrocs import _core
from metalrocs._overlay import (
    Scores,
    _check_force_fields,
    _check_opt_param,
    _check_ranking_metric,
    _finish_overlays,
    _overlay_scores,
    _ranking_values,
    _RankingMetric,
)
from metalrocs._rdkit_io import _check_positive_int
from metalrocs._shapeset import ShapeSet

_Fusion = Literal["max", "mean", "rrf"]
_Database = ShapeSet | Iterable[str | PathLike[str]]
_PAIR_BUDGET = 65_536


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


def screen(
    queries: ShapeSet,
    database: _Database,
    *,
    top_k: int = 100,
    by: _RankingMetric = "combo",
    per_molecule: bool = True,
    fusion: _Fusion = "max",
    rrf_k: int = 60,
    opt_param: float = 1.0,
    w_shape: float = 1.0,
    w_color: float = 1.0,
    chunk_size: int = _PAIR_BUDGET,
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
    hits only. Pass ``mmap=False`` to load legacy archives.
    """
    top_k = _check_positive_int(top_k, "top_k")
    chunk_size = _check_positive_int(chunk_size, "chunk_size")
    opt_param = _check_opt_param(opt_param)
    _check_ranking_metric(by)
    if fusion not in ("max", "mean", "rrf"):
        raise ValueError("fusion must be max, mean, or rrf")
    if isinstance(database, (str, PathLike)):
        raise TypeError("pass shard paths in an iterable, for example [path]")
    if fusion == "rrf":
        rrf_k = _check_positive_int(rrf_k, "rrf_k")
    capacity = _pair_capacity()
    width = min(chunk_size, max(1, capacity // len(queries)))
    height = min(len(queries), capacity // width)
    blocks = _score_blocks(queries, database, width, height, opt_param, mmap)
    scored = ((block, scores, _ranking_values(scores, by, w_shape, w_color))
              for block, scores in blocks)

    if fusion == "rrf":
        try:
            hits = _rank_rrf(scored, per_molecule, top_k, rrf_k)
        except sqlite3.Error as exc:
            raise RuntimeError(f"could not compute reciprocal rank fusion: {exc}") from exc
    else:
        hits = _rank_scores(scored, fusion, len(queries), per_molecule, top_k)
    if transforms:
        return _with_transforms(hits, queries, database, opt_param, mmap)
    return hits


def _ranges(count: int, size: int) -> Iterator[slice]:
    for start in range(0, count, size):
        yield slice(start, min(start + size, count))


def _pair_capacity() -> int:
    return min(_PAIR_BUDGET, _core._overlay_pair_capacity(True))


def _archive_id(fd: int) -> str:
    stamp = fstat(fd)
    return f"{stamp.st_dev}:{stamp.st_ino}:{stamp.st_size}:{stamp.st_mtime_ns}"


def _submit(
    queries: ShapeSet, block: _Block, opt_param: float, *, scores_only: bool,
) -> _core._PendingOverlay:
    q, db = block.q_rows, block.db_rows
    return block.database._gpu._submit_overlay_range(
        queries._gpu, q.start, q.stop - q.start, db.start, db.stop - db.start,
        opt_param, scores_only,
    )


def _score_blocks(
    queries: ShapeSet,
    database: _Database,
    width: int,
    height: int,
    opt_param: float,
    mmap: bool,
) -> Iterator[tuple[_Block, Scores]]:
    def sources():
        if isinstance(database, ShapeSet):
            yield 0, None, database, None
        else:
            for index, path in enumerate(database):
                path = Path(path)
                with path.open("rb") as file:
                    archive_id = _archive_id(file.fileno())
                    shapes = ShapeSet._load_file(file, mmap=mmap)
                yield index, path, shapes, archive_id

    def submit_blocks():
        for shard_index, path, shapes, archive_id in sources():
            _check_force_fields(queries, shapes)
            for db_rows in _ranges(len(shapes), width):
                for q_rows in _ranges(len(queries), height):
                    block = _Block(shapes, shard_index, path, q_rows, db_rows, archive_id)
                    yield block, _submit(queries, block, opt_param, scores_only=True)

    for block, result in _finish_overlays(submit_blocks()):
        yield block, _overlay_scores(queries, block.database, result, block.q_rows, block.db_rows)


def _hit(
    block: _Block, row: int, query: int, value: float, shape: float, color: float,
) -> ScreenHit:
    db = block.database
    mol_index = int(db.mol_index[row])
    return ScreenHit(
        float(value), query, block.shard_index, block.shard_path, row, mol_index,
        int(db.conf_id[row]), db.molecule_names.get(mol_index),
        int(db.offsets[row + 1]) - int(db.offsets[row]), float(shape), float(color),
        _archive_id=block.archive_id,
        _record_index=None if db._record_index is None else int(db._record_index[row]),
    )


def _rank_key(hit: ScreenHit) -> tuple[float, int, int]:
    return -hit.score, hit.shard_index, hit.conf_index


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
        query = best + block.q_rows.start
        total = values.sum(axis=0, dtype=np.float64) if fusion == "mean" else None
        for block, scores, values in group:
            best = values.argmax(axis=0)
            better = values[best, columns] > metric
            selected = best[better], columns[better]
            metric[better] = values[selected]
            shape[better] = scores.shape_tanimoto[selected]
            color[better] = scores.color_tanimoto[selected]
            query[better] = best[better] + block.q_rows.start
            if total is not None:
                total += values.sum(axis=0, dtype=np.float64)
        if total is not None:
            metric = total / query_count

        rows = np.argsort(-metric, kind="stable")
        if per_molecule:
            _, first = np.unique(block.database.mol_index[block.db_rows][rows], return_index=True)
            rows = rows[np.sort(first)]
        candidates = [
            _hit(block, int(row) + block.db_rows.start, int(query[row]), metric[row],
                 shape[row], color[row])
            for row in rows[:top_k]
        ]
        if per_molecule:
            unique = {}
            for hit in sorted(hits + candidates, key=_rank_key):
                unique.setdefault((hit.shard_index, hit.mol_index), hit)
            hits = list(unique.values())[:top_k]
        else:
            hits = sorted(hits + candidates, key=_rank_key)[:top_k]
    return hits


def _rank_rrf(
    scored: Iterator[tuple[_Block, Scores, np.ndarray]], per_molecule: bool, top_k: int, rrf_k: int,
) -> list[ScreenHit]:
    with tempfile.TemporaryDirectory(prefix="metalrocs-rank-") as tmp:
        connection = sqlite3.connect(Path(tmp) / "ranks.sqlite")
        try:
            connection.execute("PRAGMA temp_store = FILE")
            connection.execute("""
                CREATE TABLE pairs (
                    query INTEGER, shard INTEGER, entity INTEGER, conf INTEGER, mol INTEGER,
                    cid INTEGER, path TEXT, archive_id TEXT, name TEXT, atoms INTEGER,
                    metric REAL, shape REAL, color REAL, record_index INTEGER,
                    PRIMARY KEY (query, shard, entity)
                ) WITHOUT ROWID
            """)
            for block, scores, values in scored:
                db = block.database
                path = None if block.shard_path is None else str(block.shard_path)
                connection.executemany("""
                    INSERT INTO pairs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (query, shard, entity) DO UPDATE SET
                        conf = excluded.conf, cid = excluded.cid, atoms = excluded.atoms,
                        metric = excluded.metric, shape = excluded.shape, color = excluded.color,
                        record_index = excluded.record_index
                    WHERE excluded.metric > pairs.metric
                """, (
                    (q + block.q_rows.start, block.shard_index, int(db.mol_index[row])
                     if per_molecule else row, row, int(db.mol_index[row]), int(db.conf_id[row]),
                     path, block.archive_id, db.molecule_names.get(int(db.mol_index[row])),
                     int(db.offsets[row + 1]) - int(db.offsets[row]), float(values[q, col]),
                     float(scores.shape_tanimoto[q, col]), float(scores.color_tanimoto[q, col]),
                     None if db._record_index is None else int(db._record_index[row]))
                    for q in range(values.shape[0])
                    for col, row in enumerate(range(block.db_rows.start, block.db_rows.stop))
                ))
            hits = connection.execute("""
                WITH ranks AS (
                    SELECT *, row_number() OVER (
                        PARTITION BY query ORDER BY metric DESC, shard, conf
                    ) AS rank
                    FROM pairs
                ), fused AS (
                    SELECT *, sum(1.0 / (CAST(? AS REAL) + rank)) OVER w AS score,
                        row_number() OVER (
                            PARTITION BY shard, entity ORDER BY rank, query
                        ) AS best_query
                    FROM ranks
                    WINDOW w AS (
                        PARTITION BY shard, entity ORDER BY query
                        ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                    )
                )
                SELECT score, query, shard, path, archive_id, conf, mol, cid, name, atoms, shape, color, record_index
                FROM fused WHERE best_query = 1
                ORDER BY score DESC, shard, conf LIMIT ?
            """, (float(rrf_k), min(top_k, 2**63 - 1)))
            return [
                ScreenHit(score, query, shard, None if path is None else Path(path), *data,
                          _archive_id=archive_id, _record_index=record_index)
                for score, query, shard, path, archive_id, *data, record_index in hits
            ]
        finally:
            connection.close()


def _with_transforms(
    hits: list[ScreenHit], queries: ShapeSet, database: _Database, opt_param: float, mmap: bool,
) -> list[ScreenHit]:
    if not hits:
        return hits
    width = min(_PAIR_BUDGET, _core._overlay_pair_capacity(False))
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
                    raise ValueError(f"shard changed during screening: {path}")
                source = ShapeSet._load_file(file, mmap=mmap)
        for query, by_query in groupby(positions, key=lambda item: item[1].query_index):
            rows = list(by_query)
            for chunk in _ranges(len(rows), width):
                selected = rows[chunk]
                fits = source[[hit.conf_index for _, hit in selected]]
                block = _Block(fits, 0, None, slice(query, query + 1), slice(0, len(fits)))
                result = _submit(queries, block, opt_param, scores_only=False).result()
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
    side = min(block_size, isqrt(_pair_capacity()))
    for q_rows in _ranges(len(database), side):
        for db_rows in _ranges(len(database), side):
            block = _Block(database, 0, None, q_rows, db_rows)
            result = _submit(database, block, opt_param, scores_only=True).result()
            scores = _overlay_scores(database, database, result, q_rows, db_rows)
            yield q_rows, db_rows, _ranking_values(scores, by)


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
            order = np.argsort(-values, axis=1, kind="stable")[:, :k]
            indices = np.take_along_axis(candidates, order, axis=1)
            best = np.take_along_axis(values, order, axis=1)
        yield q_rows, indices, best
