import gc
import math
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from moloverlay import ColorForceField, ShapeQuery, ShapeSet, all_vs_all, knn, overlay, overlay_batch, screen
from moloverlay import _core
from moloverlay import _screen


MATRIX = np.array([
    [0.90, 0.50, 0.80, 0.30, 0.10],
    [0.10, 0.50, 0.60, 0.95, 0.10],
    [0.10, 0.50, 0.60, 0.05, 0.10],
], dtype=np.float32)


class ScoreFixture:
    """Supply known pair scores without submitting work to Metal."""

    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=np.intp)

    def _submit_overlay_range(
        self, query, q_start, n_q, db_start, n_db, opt, scores_only, *args, **kwargs
    ):
        q_rows = query.rows[q_start : q_start + n_q]
        db_rows = self.rows[db_start : db_start + n_db]
        values = MATRIX[np.ix_(q_rows, db_rows)]
        zero = np.zeros_like(values)
        return SimpleNamespace(result=lambda: (values, zero, values, zero, None, None, None, None))


def shapes(rows, molecules=None):
    count = len(rows)
    return ShapeSet(
        np.ones((count, 4), np.float32), np.arange(count + 1, dtype=np.uint32),
        np.ones(count, np.float32), np.empty((0, 4), np.float32),
        np.zeros(count + 1, np.uint32), np.zeros(count, np.float32),
        np.tile(np.eye(4, dtype=np.float32), (count, 1, 1)),
        np.asarray(rows if molecules is None else molecules, dtype=np.int32),
        np.arange(count, dtype=np.int32), np.zeros(count, dtype=np.bool_), ScoreFixture(rows),
    )


@pytest.fixture
def cpu_scores(monkeypatch):
    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 2)
    return shapes([0, 1, 2]), shapes([0, 1, 2, 3, 4], [10, 20, 30, 10, 40])


def test_max_and_mean_reduce_molecules_across_blocks(cpu_scores):
    queries, database = cpu_scores
    maximum = screen(queries, database, by="shape", top_k=3)
    assert [(hit.mol_index, hit.conf_index, hit.query_index) for hit in maximum] == [
        (10, 3, 1), (30, 2, 0), (20, 1, 0),
    ]
    mean = screen(queries, database, by="shape", fusion="mean", top_k=4)
    assert [hit.conf_index for hit in mean] == [2, 1, 3, 4]
    assert [hit.score for hit in mean] == pytest.approx([2 / 3, 0.5, 1.3 / 3, 0.1])
    conformers = screen(queries, database, by="shape", per_molecule=False, top_k=3)
    assert [hit.conf_index for hit in conformers] == [3, 0, 2]
    assert [hit.conf_id for hit in conformers] == [3, 0, 2]


def test_rrf_uses_global_molecule_ranks(cpu_scores):
    queries, database = cpu_scores
    hits = screen(queries, database, by="shape", fusion="rrf", rrf_k=1, top_k=3, chunk_size=1)
    assert [(hit.mol_index, hit.conf_index, hit.query_index) for hit in hits] == [
        (10, 0, 0), (30, 2, 2), (20, 1, 2),
    ]
    assert [hit.score for hit in hits] == pytest.approx([
        1 / 2 + 1 / 2 + 1 / 4, 1 / 3 + 1 / 3 + 1 / 2, 1 / 4 + 1 / 4 + 1 / 3,
    ])


def test_streamed_shards_with_equal_molecule_ids(cpu_scores, monkeypatch, tmp_path):
    queries, _ = cpu_scores
    shards = {
        tmp_path / "first.shapes": shapes([0, 1], [10, 10]),
        tmp_path / "second.shapes": shapes([2, 3], [10, 10]),
    }
    for path, shard in shards.items():
        shard.save(path)
    monkeypatch.setattr(ShapeSet, "_load_file", lambda file, *, mmap: shards[Path(file.name)])
    hits = screen(queries, iter(shards), top_k=10)
    assert [(hit.shard_index, hit.shard_path, hit.conf_index, hit.mol_index) for hit in hits] == [
        (1, tmp_path / "second.shapes", 1, 10), (0, tmp_path / "first.shapes", 0, 10),
    ]


def test_replaced_shard_cannot_supply_a_pose(cpu_scores, monkeypatch, tmp_path):
    queries, library = cpu_scores
    path = tmp_path / "library.shapes"
    library.save(path)
    monkeypatch.setattr(ShapeSet, "_load_file", lambda file, *, mmap: library)

    def shards():
        yield path
        library.save(path)

    with pytest.raises(ValueError, match="shard changed during screening"):
        screen(queries, shards(), top_k=1, transforms=True)


def test_mapped_archive_arrays_survive_atomic_replacement(monkeypatch, tmp_path):
    monkeypatch.setattr(_core, "Shapes", lambda *args, **kwargs: None)
    library = shapes([0, 1])
    path = tmp_path / "library.shapes"
    library.save(path)
    loaded = ShapeSet.load(path, mmap=True)
    shapes([2]).save(path)
    np.testing.assert_array_equal(loaded.mol_index, [0, 1])
    np.testing.assert_array_equal(ShapeSet.load(path, mmap=True).mol_index, [2])
    assert not loaded.atoms.flags.writeable


def test_all_vs_all_and_neighbors_are_directed(cpu_scores):
    database = shapes([0, 1, 2])
    dense = np.empty((3, 3), dtype=np.float32)
    for queries, fits, scores in all_vs_all(database, by="shape", block_size=2):
        dense[queries, fits] = scores
    np.testing.assert_array_equal(dense, MATRIX[:, :3])

    parts = list(knn(database, 8, by="shape", block_size=2))
    np.testing.assert_array_equal(np.concatenate([indices for _, indices, _ in parts]),
                                  [[2, 1], [2, 0], [1, 0]])
    np.testing.assert_allclose(np.concatenate([scores for _, _, scores in parts]),
                               [[0.8, 0.5], [0.6, 0.1], [0.5, 0.1]])


@pytest.mark.parametrize("gaussian", ["pubchem", "exact"])
def test_metal_ranges_and_mapped_hits_match_resident_overlay(mols, tmp_path, gaussian):
    force_field = ColorForceField.mills_dean() if gaussian == "exact" else None
    database = ShapeSet.from_rdkit(mols[:3], gaussian=gaussian, force_field=force_field)
    queries = database[[2, 4]]
    oracle = overlay_batch(queries, database, opt_param=0.5)
    path = tmp_path / "library.shapes"
    database.save(path)
    mapped = ShapeSet.load(path, mmap=True)
    np.testing.assert_allclose(overlay_batch(queries, mapped, opt_param=0.5).combo, oracle.combo)

    hits = screen(queries, [path], top_k=4, per_molecule=False, chunk_size=3,
                  opt_param=0.5, transforms=True)
    rows = np.argsort(-oracle.combo.max(axis=0), kind="stable")[:4]
    assert [hit.conf_index for hit in hits] == list(rows)
    for hit in hits:
        query, fit = hit.query_index, hit.conf_index
        assert query == oracle.combo[:, fit].argmax()
        assert hit.score == pytest.approx(oracle.combo[query, fit])
        np.testing.assert_allclose(hit.transform, oracle.transform[query, fit], atol=1e-6)

    expected = overlay_batch(database, database, scores_only=True).ref_tversky_combo
    dense = np.empty_like(expected)
    for queries, fits, scores in all_vs_all(mapped, by="ref_tversky_combo", block_size=3):
        dense[queries, fits] = scores
    np.testing.assert_allclose(dense, expected, atol=1e-6)


def test_screen_rejects_mismatched_force_fields(mols, tmp_path):
    queries = ShapeSet.from_rdkit(mols[:1], force_field=ColorForceField.mills_dean())
    database = ShapeSet.from_rdkit(mols[:1])
    path = tmp_path / "library.shapes"
    database.save(path)
    for source in (database, [path]):
        with pytest.raises(ValueError, match="force fields must match"):
            screen(queries, source)


def test_screen_supports_shape_query_starts_iterations_and_clash_overlap(tmp_path):
    xyz = [[-9.0, 0.0, 0.0], [9.0, 0.0, 0.0]]
    query_shape = ShapeSet.from_arrays(xyz, [1.5, 1.5], feature_coords=xyz, feature_types=[3, 3])
    query = ShapeQuery(query_shape).with_exclusions([[-8.4, 0.0, 0.0]], [1.5], weights=[1.4])
    fragment = ShapeSet.from_arrays([[2.0, 2.0, 2.0]], [1.5])
    frag_path = tmp_path / "frag.shapes"
    fragment.save(frag_path)

    for target in (fragment, [frag_path]):
        default_hits = screen(query, target, top_k=1, starts="inertial", transforms=True)
        assert default_hits[0].shape_tanimoto == pytest.approx(0.0)
        assert default_hits[0].clash_overlap == pytest.approx(0.0)

        hits = screen(
            query, target, top_k=1, starts="rings", clash_weight=1.0,
            max_preiters=8, max_postiters=20, w_shape=2.0, w_color=0.5, transforms=True,
        )
        oracle = overlay(
            query, fragment, starts="rings", clash_weight=1.0,
            max_preiters=8, max_postiters=20,
        )
        assert len(hits) == 1
        assert hits[0].score == pytest.approx(float(oracle.weighted_combo(2.0, 0.5)[0]))
        assert hits[0].clash_overlap == pytest.approx(float(oracle.clash_overlap[0]))
        np.testing.assert_allclose(hits[0].transform, oracle.transform[0], atol=1e-6)

        rrf_hits = screen(
            query, target, top_k=1, fusion="rrf", rrf_k=5,
            starts="rings", clash_weight=1.0, max_preiters=8, max_postiters=20,
        )
        assert rrf_hits[0].score == pytest.approx(1.0 / 6.0)
        assert rrf_hits[0].clash_overlap == pytest.approx(float(oracle.clash_overlap[0]))

    with pytest.raises(ValueError, match="clash_weight"):
        screen(query_shape, fragment, clash_weight=1.0)
    with pytest.raises(ValueError, match="starts"):
        screen(query_shape, fragment, **{"starts": "bad"})


def test_argmax_by_group_supports_float32_and_float64_precision():
    groups = np.array([0, 0, 1, 1], dtype=np.int32)
    f32 = np.array([[1.0, 2.0, 3.0, 3.0], [4.0, 3.0, 1.0, 2.0]], dtype=np.float32)
    np.testing.assert_array_equal(_core.argmax_by_group(f32, groups, 2), [[1, 2], [0, 3]])
    wide_f32 = np.zeros((2, 8), dtype=np.float32)
    wide_f32[:, ::2] = f32
    strided_f32 = wide_f32[:, ::2]
    assert not strided_f32.flags.c_contiguous
    np.testing.assert_array_equal(_core.argmax_by_group(strided_f32, groups, 2), [[1, 2], [0, 3]])
    np.testing.assert_array_equal(_core.argmax_by_group(f32[:, ::-1], groups, 2), [[0, 2], [0, 3]])

    f64 = np.array(
        [[1.0, 1.0 + 1e-10, 2.0 + 1e-10, 2.0], [2.0, 2.0 + 1e-10, 1.0, 1.0 + 1e-10]],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(_core.argmax_by_group(f64, groups, 2), [[1, 2], [1, 3]])
    wide_f64 = np.zeros((2, 8), dtype=np.float64)
    wide_f64[:, ::2] = f64
    strided_f64 = wide_f64[:, ::2]
    assert not strided_f64.flags.c_contiguous
    np.testing.assert_array_equal(_core.argmax_by_group(strided_f64, groups, 2), [[1, 2], [1, 3]])
    np.testing.assert_array_equal(_core.argmax_by_group(f64[:, ::-1], groups, 2), [[1, 2], [0, 2]])
    with pytest.raises(TypeError):
        _core.argmax_by_group(np.array([[1, 2, 3, 4]], dtype=np.int64), groups, 2)


def test_screen_lifts_pair_budget_clamp(monkeypatch):
    dispatched: list[tuple[int, int]] = []

    class LargeFixture:
        def __init__(self, count: int):
            self.count = count

        def _submit_overlay_range(
            self, query, q_start, n_q, db_start, n_db, opt, scores_only, *args, **kwargs
        ):
            dispatched.append((n_q, n_db))
            values = np.linspace(0.0, 1.0, n_db, dtype=np.float32)[None, :]
            zero = np.zeros_like(values)
            return SimpleNamespace(result=lambda: (values, zero, values, zero, None, None, None, None))

    def light_shapes(count: int):
        return ShapeSet(
            np.ones((1, 4), np.float32), np.arange(count + 1, dtype=np.uint32),
            np.ones(count, np.float32), np.empty((0, 4), np.float32),
            np.zeros(count + 1, np.uint32), np.zeros(count, np.float32),
            np.empty((count, 4, 4), np.float32),
            np.arange(count, dtype=np.int32),
            np.zeros(count, dtype=np.int32), np.zeros(count, dtype=np.bool_), LargeFixture(count),
        )

    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 200_000)
    hits = screen(
        light_shapes(1), light_shapes(80_000),
        by="shape", chunk_size=100_000, per_molecule=False, top_k=3,
    )
    assert dispatched == [(1, 80_000)]
    assert [hit.conf_index for hit in hits] == [79_999, 79_998, 79_997]


def _matrix_fixture(
    matrix: np.ndarray, mols, *, clash: np.ndarray | None = None, record_index: np.ndarray | None = None,
):
    class MatrixGpu:
        def __init__(self, rows):
            self.rows = rows

        def _submit_overlay_range(
            self, query, q_start, n_q, db_start, n_db, opt, scores_only, *args, **kwargs
        ):
            vals = matrix[q_start : q_start + n_q, db_start : db_start + n_db]
            zero = np.zeros_like(vals)
            cl = None if clash is None else clash[q_start : q_start + n_q, db_start : db_start + n_db]
            return SimpleNamespace(result=lambda: (vals, zero, vals, zero, None, None, None, cl))

    count = len(mols)
    return ShapeSet(
        np.ones((count, 4), np.float32), np.arange(count + 1, dtype=np.uint32),
        np.ones(count, np.float32), np.empty((0, 4), np.float32),
        np.zeros(count + 1, np.uint32), np.zeros(count, np.float32),
        np.tile(np.eye(4, dtype=np.float32), (count, 1, 1)),
        np.asarray(mols, dtype=np.int32),
        np.arange(count, dtype=np.int32), np.zeros(count, dtype=np.bool_), MatrixGpu(mols),
        molecule_names={int(m): f"mol_{int(m)}" for m in np.unique(mols)},
        _record_index=None if record_index is None else np.asarray(record_index, dtype=np.int64),
    )


def _reference_rank_scores(matrix: np.ndarray, mols: np.ndarray, fusion: str, per_molecule: bool, top_k: int):
    if fusion == "max":
        metric = matrix.max(axis=0)
    else:
        metric = matrix.mean(axis=0, dtype=np.float64)
    order = np.argsort(-metric, kind="stable")
    if per_molecule:
        _, first = np.unique(mols[order], return_index=True)
        order = order[np.sort(first)]
    return [(int(row), float(metric[row])) for row in order[:top_k]]


def test_rank_scores_and_knn_argpartition_tie_parity(monkeypatch):
    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 6)
    matrix = np.array([
        [0.5, 0.8, 0.5, 0.8, 0.2, 0.8, 0.5, 0.9],
        [0.5, 0.4, 0.5 + 1e-7, 0.4, 0.2, 0.4, 0.5, 0.1],
    ], dtype=np.float32)
    q_set = shapes([0, 1])
    for mol_ids in (
        np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32),
        np.array([0, 0, 1, 1, 1, 2, 2, 3], dtype=np.int32),
        np.array([3, 1, 3, 0, 2, 1, 0, 2], dtype=np.int32),
    ):
        db = _matrix_fixture(matrix, mol_ids)
        for fusion in ("max", "mean"):
            for per_molecule in (True, False):
                for top_k in (1, 3, 4, 10):
                    actual = screen(
                        q_set, db, by="shape", fusion=fusion, per_molecule=per_molecule,
                        top_k=top_k, chunk_size=6,
                    )
                    expected = _reference_rank_scores(matrix, mol_ids, fusion, per_molecule, top_k)
                    assert [(h.conf_index, h.score) for h in actual] == expected

    square = np.array([
        [1.0, 0.8, 0.8, 0.8, 0.5],
        [0.8, 1.0, 0.8, 0.8, 0.8],
        [0.7, 0.7, 1.0, 0.7, 0.7],
        [0.6, 0.9, 0.6, 1.0, 0.6],
        [0.5, 0.5, 0.8, 0.5, 1.0],
    ], dtype=np.float32)
    sq_db = _matrix_fixture(square, [0, 1, 2, 3, 4])
    for k in (1, 2, 3, 4):
        parts = list(knn(sq_db, k, by="shape", block_size=2))
        got_idx = np.concatenate([idx for _, idx, _ in parts], axis=0)
        got_val = np.concatenate([val for _, _, val in parts], axis=0)
        masked = square.copy()
        np.fill_diagonal(masked, -np.inf)
        ref_order = np.argsort(-masked, axis=1, kind="stable")[:, :k]
        np.testing.assert_array_equal(got_idx, ref_order)
        np.testing.assert_array_equal(got_val, np.take_along_axis(masked, ref_order, axis=1))


def test_all_vs_all_double_buffers_submissions(monkeypatch):
    events: list[tuple[str, int, int]] = []

    class TraceGpu:
        def _submit_overlay_range(self, query, q_start, n_q, db_start, n_db, opt, scores_only):
            events.append(("submit", q_start, db_start))
            vals = np.ones((n_q, n_db), dtype=np.float32)
            zero = np.zeros_like(vals)

            def collect():
                events.append(("result", q_start, db_start))
                return vals, zero, vals, zero, None, None, None, None

            return SimpleNamespace(result=collect)

    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 16)
    db = ShapeSet(
        np.ones((4, 4), np.float32), np.arange(5, dtype=np.uint32),
        np.ones(4, np.float32), np.empty((0, 4), np.float32),
        np.zeros(5, np.uint32), np.zeros(4, np.float32),
        np.tile(np.eye(4, dtype=np.float32), (4, 1, 1)),
        np.arange(4, dtype=np.int32), np.arange(4, dtype=np.int32),
        np.zeros(4, dtype=np.bool_), TraceGpu(),
    )
    list(all_vs_all(db, by="shape", block_size=2))
    assert events[:3] == [
        ("submit", 0, 0),
        ("submit", 0, 2),
        ("result", 0, 0),
    ]


def _reference_rrf(shard_specs, per_molecule: bool, top_k: int, rrf_k: int):
    entries = []
    for shard_idx, (matrix, mols, clash) in enumerate(shard_specs):
        q_count, n_db = matrix.shape
        for q in range(q_count):
            best_by_entity = {}
            for conf in range(n_db):
                entity = int(mols[conf]) if per_molecule else conf
                val = float(matrix[q, conf])
                prev = best_by_entity.get(entity)
                if prev is None or val > prev[0]:
                    cl = None if clash is None else float(clash[q, conf])
                    best_by_entity[entity] = (val, shard_idx, conf, int(mols[conf]), cl)
            entries.append((q, best_by_entity))

    by_query: dict[int, list] = {}
    for q, best_by_entity in entries:
        by_query.setdefault(q, []).extend(best_by_entity.items())

    fused: dict[tuple[int, int], list] = {}
    for q, items in by_query.items():
        ranked = sorted(items, key=lambda kv: (-kv[1][0], kv[1][1], kv[1][2]))
        for rank, (entity, (val, shard_idx, conf, mol, cl)) in enumerate(ranked, start=1):
            key = (shard_idx, entity)
            contrib = 1.0 / (float(rrf_k) + rank)
            if key not in fused:
                fused[key] = [[contrib], rank, q, shard_idx, conf, mol, val, cl]
            else:
                fused[key][0].append(contrib)
                if rank < fused[key][1]:
                    fused[key][1:] = [rank, q, shard_idx, conf, mol, val, cl]

    summarized = [
        (math.fsum(terms), best_rank, q, shard_idx, conf, mol, val, cl)
        for terms, best_rank, q, shard_idx, conf, mol, val, cl in fused.values()
    ]
    ordered = sorted(summarized, key=lambda item: (-item[0], item[3], item[4]))
    return ordered[:top_k]


def test_fast_exact_rrf_matches_reference_oracle(monkeypatch, tmp_path):
    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 6)
    m0 = np.array([
        [0.8, 0.8, 0.6, 0.9, 0.5],
        [0.4, 0.9, 0.6, 0.4, 0.9],
        [0.7, 0.7, 0.8, 0.3, 0.5],
    ], dtype=np.float32)
    c0 = np.arange(15, dtype=np.float32).reshape(3, 5) * 0.1
    mols0 = np.array([10, 20, 10, 30, 20], dtype=np.int32)

    m1 = np.array([
        [0.9, 0.5, 0.8, 0.7],
        [0.5, 0.9, 0.8, 0.1],
        [0.2, 0.7, 0.6, 0.8],
    ], dtype=np.float32)
    c1 = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.2
    mols1 = np.array([10, 10, 20, 20], dtype=np.int32)

    shards = {
        tmp_path / "s0.shapes": _matrix_fixture(m0, mols0, clash=c0),
        tmp_path / "s1.shapes": _matrix_fixture(m1, mols1, clash=c1),
    }
    for path, db in shards.items():
        db.save(path)
    monkeypatch.setattr(ShapeSet, "_load_file", lambda file, *, mmap: shards[Path(file.name)])
    queries = shapes([0, 1, 2])

    for per_molecule in (True, False):
        for top_k in (2, 4, 20):
            hits = screen(
                queries, list(shards), by="shape", fusion="rrf", rrf_k=3,
                per_molecule=per_molecule, top_k=top_k, chunk_size=6,
            )
            ref = _reference_rrf([(m0, mols0, c0), (m1, mols1, c1)], per_molecule, top_k, 3)
            assert len(hits) == len(ref)
            for hit, (score, _, q, shard, conf, mol, val, cl) in zip(hits, ref):
                assert hit.score == pytest.approx(score)
                assert (hit.query_index, hit.shard_index, hit.conf_index, hit.mol_index) == (
                    q, shard, conf, mol,
                )
                assert hit.name == f"mol_{mol}"
                assert hit.shape_tanimoto == pytest.approx(val)
                assert hit.clash_overlap == pytest.approx(cl)


def test_rrf_preserves_exact_tie_order_at_default_rrf_k(monkeypatch):
    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 24)
    tie_matrix = np.array([
        [0.90, 0.10, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30],
        [0.20, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.10],
        [0.10, 0.20, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40],
    ], dtype=np.float32)
    db = _matrix_fixture(tie_matrix, np.arange(8, dtype=np.int32))
    queries = shapes([0, 1, 2])
    expected_tie = math.fsum([1.0 / 61.0, 1.0 / 67.0, 1.0 / 68.0])

    top8 = screen(queries, db, by="shape", fusion="rrf", rrf_k=60, per_molecule=False, top_k=8)
    positions = {hit.conf_index: idx for idx, hit in enumerate(top8)}
    assert positions[0] < positions[1]
    assert top8[positions[0]].score == expected_tie
    assert top8[positions[1]].score == expected_tie

    top5 = screen(queries, db, by="shape", fusion="rrf", rrf_k=60, per_molecule=False, top_k=5)
    assert [hit.conf_index for hit in top5] == [2, 3, 4, 5, 0]


def test_grouped_rrf_initializes_hits_with_negative_inf_metrics(monkeypatch):
    coords = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    radii = np.array([1.7, 1.7, 1.7, 1.7])
    f_coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    f_types = np.array([1, 1], dtype=np.int32)
    db = ShapeSet.from_arrays(
        coords,
        radii,
        offsets=[0, 2, 4],
        feature_coords=f_coords,
        feature_types=f_types,
        feature_offsets=[0, 1, 2],
        mol_index=[0, 0],
        conf_id=[0, 1],
    )
    query = ShapeSet.from_arrays(coords[:2], radii[:2], feature_coords=f_coords[:1], feature_types=f_types[:1])
    with np.errstate(over="ignore"):
        hits = screen(
            query,
            db,
            by="combo",
            fusion="rrf",
            w_shape=-1.70141195629915e38,
            w_color=-1.701411489803729e38,
            per_molecule=True,
            chunk_size=1,
        )
    assert len(hits) == 1
    assert hits[0].mol_index == 0
    assert hits[0].conf_index == 0
    assert hits[0].score == pytest.approx(1.0 / 61.0)
    assert math.isfinite(hits[0].shape_tanimoto)
    assert math.isfinite(hits[0].color_tanimoto)

    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 1)
    neg_inf = np.array([[-np.inf, -np.inf, -np.inf]], dtype=np.float32)
    inf_db = _matrix_fixture(neg_inf, np.array([0, 0, 1], dtype=np.int32))
    inf_hits = screen(shapes([0]), inf_db, by="shape", fusion="rrf", per_molecule=True, chunk_size=1)
    assert [(h.mol_index, h.conf_index) for h in inf_hits] == [(0, 0), (1, 2)]
    assert [h.score for h in inf_hits] == pytest.approx([1.0 / 61.0, 1.0 / 62.0])


def test_rrf_handles_split_chunks_non_monotonic_mols_and_record_index(monkeypatch, tmp_path):
    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 4)
    m0 = np.array([
        [0.2, 0.9, 0.4, 0.7, 0.3, 0.6],
        [0.5, 0.1, 0.8, 0.4, 0.2, 0.7],
    ], dtype=np.float32)
    mols0 = np.array([0, 0, 0, 0, 0, 1], dtype=np.int32)
    rec0 = np.array([10, 12, 14, 16, 18, 25], dtype=np.int64)

    m1 = np.array([
        [0.3, 0.8, 0.5, 0.6, 0.9],
        [0.7, 0.4, 0.9, 0.2, 0.1],
    ], dtype=np.float32)
    mols1 = np.array([2, 0, 2, 1, 0], dtype=np.int32)
    rec1 = np.array([200, 201, 202, 203, 204], dtype=np.int64)

    shards = {
        tmp_path / "s0.shapes": _matrix_fixture(m0, mols0, record_index=rec0),
        tmp_path / "s1.shapes": _matrix_fixture(m1, mols1, record_index=rec1),
    }
    for path, db in shards.items():
        db.save(path)
    monkeypatch.setattr(ShapeSet, "_load_file", lambda file, *, mmap: shards[Path(file.name)])
    queries = shapes([0, 1])

    hits = screen(
        queries, list(shards), by="shape", fusion="rrf", rrf_k=5,
        per_molecule=True, top_k=10, chunk_size=4,
    )
    ref = _reference_rrf([(m0, mols0, None), (m1, mols1, None)], True, 10, 5)
    expected_records = [rec0, rec1]
    assert len(hits) == len(ref)
    for hit, (score, _, q, shard, conf, mol, val, _) in zip(hits, ref):
        assert hit.score == pytest.approx(score)
        assert (hit.query_index, hit.shard_index, hit.conf_index, hit.mol_index) == (q, shard, conf, mol)
        assert hit._record_index == int(expected_records[shard][conf])
        assert hit.shape_tanimoto == pytest.approx(val)


def test_rrf_spool_evicts_open_query_files_beyond_fd_cap(monkeypatch):
    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 1)
    rng = np.random.default_rng(70)
    matrix = rng.random((70, 5), dtype=np.float32)
    mols = np.array([0, 0, 1, 2, 1], dtype=np.int32)
    queries = shapes(np.zeros(70, dtype=np.intp))
    db = _matrix_fixture(matrix, mols)

    for per_molecule in (True, False):
        hits = screen(queries, db, by="shape", fusion="rrf", per_molecule=per_molecule, top_k=3, chunk_size=1)
        ref = _reference_rrf([(matrix, mols, None)], per_molecule, 3, 60)
        assert len(hits) == len(ref)
        for hit, (score, _, q, _, conf, mol, val, _) in zip(hits, ref):
            assert hit.score == pytest.approx(score)
            assert (hit.query_index, hit.conf_index, hit.mol_index) == (q, conf, mol)
            assert hit.shape_tanimoto == pytest.approx(val)


def test_external_rrf_matches_in_memory_and_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(_core, "_overlay_pair_capacity", lambda _: 4)
    rng = np.random.default_rng(1234)
    m0 = np.array([
        [0.90, 0.10, 0.70, 0.40, 0.30, 0.80, -np.inf],
        [0.20, 0.90, 0.70, 0.60, 0.50, 0.10, 0.05],
        [0.10, 0.20, 0.90, 0.80, 0.60, 0.50, 0.30],
        [0.45, 0.35, 0.25, 0.15, 0.95, 0.65, 0.55],
        [0.55, 0.65, 0.15, 0.75, 0.25, 0.85, 0.95],
    ], dtype=np.float32)
    mols0 = np.array([0, 0, 2, 1, 2, 0, 3], dtype=np.int32)
    c0 = rng.random((5, 7), dtype=np.float32)
    rec0 = np.array([100, 101, 102, 103, 104, 105, 106], dtype=np.int64)

    m1 = np.array([
        [0.35, 0.85, 0.55, 0.65, 0.25],
        [0.75, 0.45, 0.90, 0.15, 0.85],
        [0.60, 0.30, 0.40, 0.95, 0.50],
        [0.15, 0.70, 0.60, 0.30, 0.80],
        [0.50, 0.20, 0.30, 0.40, 0.90],
    ], dtype=np.float32)
    mols1 = np.array([1, 0, 1, 2, 0], dtype=np.int32)
    c1 = rng.random((5, 5), dtype=np.float32)
    rec1 = np.array([200, 201, 202, 203, 204], dtype=np.int64)

    shards = {
        tmp_path / "ext_s0.shapes": _matrix_fixture(m0, mols0, clash=c0, record_index=rec0),
        tmp_path / "ext_s1.shapes": _matrix_fixture(m1, mols1, clash=c1, record_index=rec1),
    }
    for path, db in shards.items():
        db.save(path)
    monkeypatch.setattr(ShapeSet, "_load_file", lambda file, *, mmap: shards[Path(file.name)])
    queries = shapes([0, 1, 2, 3, 4])

    in_mem_cases = {}
    for per_molecule in (True, False):
        for chunk_size in (1, 10):
            in_mem_cases[(per_molecule, chunk_size)] = screen(
                queries, list(shards), by="combo", fusion="rrf", rrf_k=60,
                w_shape=1.5, w_color=0.5, clash_weight=0.0,
                per_molecule=per_molecule, top_k=12, chunk_size=chunk_size,
            )

    monkeypatch.setattr(_screen, "_RRF_IN_MEMORY_LIMIT", 3)
    monkeypatch.setattr(_screen, "_RRF_MERGE_FANIN", 2)
    for per_molecule in (True, False):
        for chunk_size in (1, 10):
            ext_hits = screen(
                queries, list(shards), by="combo", fusion="rrf", rrf_k=60,
                w_shape=1.5, w_color=0.5, clash_weight=0.0,
                per_molecule=per_molecule, top_k=12, chunk_size=chunk_size,
            )
            mem_hits = in_mem_cases[(per_molecule, chunk_size)]
            assert len(ext_hits) == len(mem_hits)
            for ext_h, mem_h in zip(ext_hits, mem_hits):
                assert ext_h.score == mem_h.score
                assert ext_h.query_index == mem_h.query_index
                assert ext_h.shard_index == mem_h.shard_index
                assert ext_h.conf_index == mem_h.conf_index
                assert ext_h.mol_index == mem_h.mol_index
                assert ext_h._record_index == mem_h._record_index
                assert ext_h.shape_tanimoto == mem_h.shape_tanimoto
                assert ext_h.color_tanimoto == mem_h.color_tanimoto
                assert ext_h.clash_overlap == mem_h.clash_overlap

            ref = _reference_rrf(
                [(2.0 * m0, mols0, c0), (2.0 * m1, mols1, c1)],
                per_molecule, 12, 60,
            )
            assert [(h.shard_index, h.conf_index, h.mol_index) for h in ext_hits] == [
                (r[3], r[4], r[5]) for r in ref
            ]


def test_rrf_materialize_streams_names_per_shard_and_promotes_large_ids(monkeypatch, tmp_path):
    from moloverlay._cli import _hit_record_index
    from moloverlay._shapeset_io import encode_names

    local_idx = np.array([0, 5, 10], dtype=np.int32)
    large = _screen._global_ids(2**31 - 2, local_idx)
    assert large.dtype == np.int64
    assert large.tolist() == [2**31 - 2, 2**31 + 3, 2**31 + 8]
    huge = _screen._global_ids(2**31 + 10, np.array([1, 2], dtype=np.int32))
    assert huge.tolist() == [2**31 + 11, 2**31 + 12]

    meta_dtype = np.dtype([
        ("mol_index", "<i4"),
        ("conf_id", "<i4"),
        ("atoms", "<i4"),
        ("record_index", "<i8"),
    ])
    meta_path = tmp_path / "meta.bin"
    names_path = tmp_path / "names.bin"
    shard_infos = []
    with meta_path.open("w+b") as meta_buf, names_path.open("w+b") as names_buf:
        meta_row = np.empty(1, dtype=meta_dtype)
        gconf_pos = 0
        for s in range(3):
            n_mols = 2 if s == 0 else 1
            names_map = {}
            for m in range(n_mols):
                meta_row["mol_index"][0] = m
                meta_row["conf_id"][0] = 0
                meta_row["atoms"][0] = 3
                meta_row["record_index"][0] = -1 if s == 2 else -2
                meta_buf.write(meta_row.tobytes())
                names_map[m] = f"s{s}_mol_{m}"
            enc = encode_names(names_map).tobytes()
            off = names_buf.tell()
            names_buf.write(enc)
            shard_infos.append(_screen._RrfShard(s, Path(f"s{s}.shapes"), None, gconf_pos, n_mols, off, len(enc)))
            gconf_pos += n_mols

        meta_buf.flush()
        names_buf.flush()
        winner_rows = [
            (0.9, 0, 3, 0.8, 0.1, None),
            (0.8, 0, 0, 0.7, 0.1, None),
            (0.75, 0, 1, 0.65, 0.1, None),
            (0.7, 0, 2, 0.6, 0.1, None),
        ]
        class _TrackedDict(dict):
            pass

        decoded_counts: list[int] = []
        live_dicts: list[weakref.ref[_TrackedDict]] = []
        max_live = 0
        orig_decode = _screen.decode_names

        def counting_decode(raw):
            nonlocal max_live
            gc.collect()
            assert sum(ref() is not None for ref in live_dicts) == 0
            tracked = _TrackedDict(orig_decode(raw))
            live_dicts.append(weakref.ref(tracked))
            max_live = max(max_live, sum(ref() is not None for ref in live_dicts))
            decoded_counts.append(len(tracked))
            return tracked

        monkeypatch.setattr(_screen, "decode_names", counting_decode)
        hits = _screen._materialize_rrf_hits(winner_rows, shard_infos, meta_buf, meta_dtype, names_buf)
        assert [h.name for h in hits] == ["s2_mol_0", "s0_mol_0", "s0_mol_1", "s1_mol_0"]
        assert len(decoded_counts) == 3
        assert len(live_dicts) == 3
        assert max_live == 1
        gc.collect()
        assert sum(ref() is not None for ref in live_dicts) == 0
        assert hits[0]._record_index == -1
        assert hits[1]._record_index is None
        with pytest.raises(ValueError, match="concatenated grouped sources"):
            _hit_record_index(hits[0])


def test_knn_single_conformer_database(mols):
    single = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    blocks = list(knn(single, 3))
    assert len(blocks) == 1
    rows, indices, scores = blocks[0]
    assert rows == slice(0, 1)
    assert indices.shape == (1, 0)
    assert scores.shape == (1, 0)
