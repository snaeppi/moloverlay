import numpy as np
import pytest
from rdkit.Chem import rdShapeAlign

import oracle
from conftest import embed
from metalrocs import ShapeSet, overlay, score, score_batch


def test_score_matches_oracle_and_score_mol(mols):
    database = ShapeSet.from_rdkit(mols)
    colors = rdShapeAlign.ShapeInputOptions()
    overlap_error, shape_error, color_error, color_seen = [], [], [], 0
    for i in range(0, len(mols), 4):
        query = ShapeSet.from_rdkit([mols[i]], conf_ids=[0])
        result = score(query, database)
        for k in range(len(database)):
            j, conf = int(database.mol_index[k]), int(database.conf_id[k])
            expected = oracle.overlap(oracle.input_atoms(query, 0), oracle.input_atoms(database, k))
            overlap_error.append(abs(result.overlap[k] - expected) / expected)
            shape, color = rdShapeAlign.ScoreMol(mols[i], mols[j], colors, colors, 0, conf)
            shape_error.append(abs(result.shape_tanimoto[k] - shape))
            color_error.append(abs(result.color_tanimoto[k] - color))
            color_seen += color > 0.01
    overlap_error, shape_error, color_error = map(np.array, (overlap_error, shape_error, color_error))
    print(
        f"\n{len(overlap_error)} pairs, {color_seen} with color Tanimoto above 0.01, overlap max rel error"
        f" {overlap_error.max():.2e}, max |delta| vs ScoreMol: shape {shape_error.max():.2e},"
        f" color {color_error.max():.2e}"
    )
    assert color_seen > len(color_error) / 2
    assert overlap_error.max() < 1e-4
    assert shape_error.max() < 1e-4
    assert color_error.max() < 1e-4


def test_color_is_zero_without_a_shared_feature_type():
    octane, hexane, benzene = embed("CCCCCCCC", 1), embed("CCCCCC", 1), embed("c1ccccc1", 1)
    result = score(ShapeSet.from_rdkit([octane]), ShapeSet.from_rdkit([hexane, benzene]))
    assert result.color_tanimoto.tolist() == [0.0, 0.0]
    assert np.all(result.shape_tanimoto > 0.3)


def test_query_with_several_conformers_is_rejected(mols):
    queries = ShapeSet.from_rdkit(mols[:2], conf_ids=[0, 0])
    database = ShapeSet.from_rdkit(mols[:1])
    with pytest.raises(ValueError):
        score(queries, database)
    with pytest.raises(ValueError):
        overlay(queries, database)


def test_score_batch_matches_single_query_and_rdkit(mols):
    database = ShapeSet.from_rdkit(mols)
    single_q = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    single_batch = score_batch(single_q, database)
    assert single_batch.shape_tanimoto.shape == (1, len(database))
    assert single_batch.transform.shape == (1, len(database), 4, 4)
    single = score(single_q, database)
    np.testing.assert_array_equal(single_batch.shape_tanimoto[0], single.shape_tanimoto)
    np.testing.assert_array_equal(single_batch.color_tanimoto[0], single.color_tanimoto)
    np.testing.assert_array_equal(single_batch.overlap[0], single.overlap)

    queries = ShapeSet.from_rdkit(mols[:5], conf_ids=[0] * 5)
    batch = score_batch(queries, database)
    assert batch.shape_tanimoto.shape == (5, len(database))
    assert batch.color_tanimoto.shape == (5, len(database))
    assert batch.overlap.shape == (5, len(database))
    assert batch.transform.shape == (5, len(database), 4, 4)
    colors = rdShapeAlign.ShapeInputOptions()
    for q in range(5):
        ref = score(ShapeSet.from_rdkit([mols[q]], conf_ids=[0]), database)
        np.testing.assert_array_equal(batch.shape_tanimoto[q], ref.shape_tanimoto)
        np.testing.assert_array_equal(batch.color_tanimoto[q], ref.color_tanimoto)
        np.testing.assert_array_equal(batch.overlap[q], ref.overlap)
        np.testing.assert_array_equal(batch.transform[q], ref.transform)
        for k in range(len(database)):
            j, conf = int(database.mol_index[k]), int(database.conf_id[k])
            shape, color = rdShapeAlign.ScoreMol(mols[q], mols[j], colors, colors, 0, conf)
            assert abs(batch.shape_tanimoto[q, k] - shape) < 1e-4
            assert abs(batch.color_tanimoto[q, k] - color) < 1e-4


def test_score_and_batch_scores_only(mols):
    database = ShapeSet.from_rdkit(mols)
    query = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    queries = ShapeSet.from_rdkit(mols[:5], conf_ids=[0] * 5)

    full_single = score(query, database)
    lean_single = score(query, database, scores_only=True)
    assert lean_single.transform is None
    np.testing.assert_array_equal(lean_single.shape_tanimoto, full_single.shape_tanimoto)
    np.testing.assert_array_equal(lean_single.color_tanimoto, full_single.color_tanimoto)
    np.testing.assert_array_equal(lean_single.overlap, full_single.overlap)

    best_single_full = full_single.best_per_molecule(database)
    best_single_lean = lean_single.best_per_molecule(database)
    assert best_single_lean.transform is None
    for field in (
        "mol_index",
        "conf_index",
        "conf_id",
        "shape_tanimoto",
        "color_tanimoto",
        "overlap",
        "combo",
    ):
        np.testing.assert_array_equal(
            getattr(best_single_lean, field), getattr(best_single_full, field)
        )

    full_batch = score_batch(queries, database)
    lean_batch = score_batch(queries, database, scores_only=True)
    assert lean_batch.transform is None
    np.testing.assert_array_equal(lean_batch.shape_tanimoto, full_batch.shape_tanimoto)
    np.testing.assert_array_equal(lean_batch.color_tanimoto, full_batch.color_tanimoto)
    np.testing.assert_array_equal(lean_batch.overlap, full_batch.overlap)

    best_full = full_batch.best_per_molecule(database)
    best_lean = lean_batch.best_per_molecule(database)
    assert best_lean.transform is None
    for field in (
        "mol_index",
        "conf_index",
        "conf_id",
        "shape_tanimoto",
        "color_tanimoto",
        "overlap",
        "combo",
    ):
        np.testing.assert_array_equal(getattr(best_lean, field), getattr(best_full, field))
