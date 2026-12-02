from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from metalrocs import ColorForceField, ShapeQuery, ShapeSet, all_vs_all, knn, overlay, overlay_batch, screen
from metalrocs import _core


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
        tmp_path / "first.mrocs": shapes([0, 1], [10, 10]),
        tmp_path / "second.mrocs": shapes([2, 3], [10, 10]),
    }
    for path, shard in shards.items():
        shard.save(path)
    monkeypatch.setattr(ShapeSet, "_load_file", lambda file, *, mmap: shards[Path(file.name)])
    hits = screen(queries, iter(shards), top_k=10)
    assert [(hit.shard_index, hit.shard_path, hit.conf_index, hit.mol_index) for hit in hits] == [
        (1, tmp_path / "second.mrocs", 1, 10), (0, tmp_path / "first.mrocs", 0, 10),
    ]


def test_replaced_shard_cannot_supply_a_pose(cpu_scores, monkeypatch, tmp_path):
    queries, library = cpu_scores
    path = tmp_path / "library.mrocs"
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
    path = tmp_path / "library.mrocs"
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
    path = tmp_path / "library.mrocs"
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
    path = tmp_path / "library.mrocs"
    database.save(path)
    for source in (database, [path]):
        with pytest.raises(ValueError, match="force fields must match"):
            screen(queries, source)


def test_screen_supports_shape_query_starts_iterations_and_clash_overlap(tmp_path):
    xyz = [[-9.0, 0.0, 0.0], [9.0, 0.0, 0.0]]
    query_shape = ShapeSet.from_arrays(xyz, [1.5, 1.5], feature_coords=xyz, feature_types=[3, 3])
    query = ShapeQuery(query_shape).with_exclusions([[-8.4, 0.0, 0.0]], [1.5], weights=[1.4])
    fragment = ShapeSet.from_arrays([[2.0, 2.0, 2.0]], [1.5])
    frag_path = tmp_path / "frag.mrocs"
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
