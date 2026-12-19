import numpy as np
import pytest
from rdkit.Chem import rdShapeAlign

import oracle
from conftest import embed
from moloverlay import ShapeSet, overlay, overlay_batch, score, score_batch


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


def test_exact_gaussian_scores_outside_pubchem_cutoff(tmp_path):
    query = ShapeSet.from_arrays([[0, 0, 0]], [3.0], gaussian="exact")
    database = ShapeSet.from_arrays([[5, 0, 0]], [3.0], gaussian="exact")
    path = tmp_path / "exact.shapes"
    database.save(path)
    loaded = ShapeSet.load(path, mmap=True)
    alpha = np.pi / (4 * np.pi / (3 * 2.7)) ** (2 / 3) / 9
    expected = 2.7**2 * (np.pi / (2 * alpha)) ** 1.5 * np.exp(-alpha * 25 / 2)
    np.testing.assert_allclose(score(query, loaded).overlap, expected, rtol=2e-6)
    np.testing.assert_allclose(overlay(query, loaded).shape_tanimoto, 1.0, atol=1e-6)
    pubchem = ShapeSet.from_arrays([[0, 0, 0]], [3.0])
    with pytest.raises(ValueError):
        score(pubchem, loaded)


@pytest.mark.parametrize("opt_param", [None, 1.0, 0.25])
def test_extended_metrics_match_gaussian_oracle(opt_param):
    ref_radii = np.array([1.2, 1.7])
    fit_radii = np.array([1.7, 1.2, 1.3, 1.4])
    queries = ShapeSet.from_arrays(
        np.zeros((2, 3)), ref_radii, [0, 1, 2],
        feature_coords=[[0, 0, 0]], feature_types=[1], feature_offsets=[0, 1, 1],
    )
    database = ShapeSet.from_arrays(
        np.zeros((4, 3)), fit_radii, [0, 1, 2, 3, 4],
        feature_coords=[[0, 0, 0], [0, 0, 0], [0, 0, 0], [0.7, 0, 0]],
        feature_types=[1, 1, 2, 1], feature_offsets=[0, 2, 3, 4, 4],
        mol_index=[5, 5, 9, 9],
    )
    if opt_param is None:
        batch = score_batch(queries, database, scores_only=True)
        single = score(queries[0], database)
    else:
        batch = overlay_batch(queries, database, opt_param=opt_param, scores_only=True)
        single = overlay(queries[0], database, opt_param=opt_param)

    kappa = np.pi / (4 * np.pi / (3 * oracle.P)) ** (2 / 3)
    alpha_ref = kappa / ref_radii[:, None] ** 2
    alpha_fit = kappa / fit_radii ** 2
    shape_overlap = oracle.P**2 * (np.pi / (alpha_ref + alpha_fit)) ** 1.5
    ref_shape = oracle.P**2 * (np.pi / (2 * alpha_ref)) ** 1.5
    fit_shape = oracle.P**2 * (np.pi / (2 * alpha_fit)) ** 1.5
    alpha_color = kappa / 1.08265**2
    unit = oracle.P**2 * (np.pi / (2 * alpha_color)) ** 1.5
    shifted = unit * (1 - alpha_color * 0.7**2 / (2 * 1024)) ** 1024
    color_overlap = np.array([[2 * unit, 0, shifted, 0], [0, 0, 0, 0]])
    ref_color = np.array([[unit], [0]])
    fit_color = unit * np.array([4, 1, 1, 0])

    def color_tversky(ref_weight, fit_weight):
        denom = ref_weight * ref_color + fit_weight * fit_color
        return np.divide(color_overlap, denom, where=denom > 0, out=np.zeros_like(color_overlap))

    ref_tversky = shape_overlap / (0.95 * ref_shape + 0.05 * fit_shape)
    fit_tversky = shape_overlap / (0.05 * ref_shape + 0.95 * fit_shape)
    expected = {
        "overlap": shape_overlap,
        "color_overlap": color_overlap,
        "ref_tversky": ref_tversky,
        "fit_tversky": fit_tversky,
        "ref_color_tversky": color_tversky(0.95, 0.05),
        "fit_color_tversky": color_tversky(0.05, 0.95),
        "ref_tversky_combo": ref_tversky + color_tversky(0.95, 0.05),
        "fit_tversky_combo": fit_tversky + color_tversky(0.05, 0.95),
        "scaled_color": color_tversky(1.0, 0.0),
    }
    best = batch.best_per_molecule(database, by="scaled_color")
    np.testing.assert_array_equal(best.conf_index, [[0, 2], [0, 2]])
    assert best.transform is None
    for name, value in expected.items():
        np.testing.assert_allclose(getattr(batch, name), value, rtol=1e-5)
        np.testing.assert_allclose(getattr(single, name), value[0], rtol=1e-5)
        np.testing.assert_allclose(getattr(best, name), value[:, [0, 2]], rtol=1e-5)

    np.testing.assert_allclose(single.weighted_combo(0.65, 0.35),
                               0.65 * single.shape_tanimoto + 0.35 * single.color_tanimoto)
    assert single.best_per_molecule(database, w_shape=0).conf_index[0] == 0
    assert single.best_per_molecule(database, w_color=0).conf_index[0] == 1
    for weight in (np.nan, np.inf, 1e100, 3e38):
        with pytest.raises(ValueError, match="finite absolute sum within float32 range"):
            single.weighted_combo(w_shape=3e38, w_color=weight)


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
