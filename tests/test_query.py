import numpy as np
import pytest

from metalrocs import ShapeQuery, ShapeSet, overlay, overlay_shards, score


def _one_atom(x):
    xyz = [[x, 0, 0]]
    return ShapeSet.from_arrays(xyz, [1.5], feature_coords=xyz, feature_types=[1])


def test_consensus_uses_weighted_shape_and_color_densities():
    left, right = _one_atom(-8), _one_atom(8)
    query = ShapeQuery.from_consensus([left, right], weights=[3, 1])
    result = score(query, ShapeSet.concat([left, right]))
    np.testing.assert_allclose(result.overlap, left.self_overlap[0] * np.array([0.75, 0.25]), rtol=1e-6)
    np.testing.assert_allclose(result.color_overlap, left.self_color[0] * np.array([0.75, 0.25]), rtol=1e-6)
    np.testing.assert_allclose(query.shape.self_overlap, left.self_overlap * (0.75**2 + 0.25**2), rtol=1e-6)


def test_query_pharmacophore_edits_and_round_trip(tmp_path):
    shape = _one_atom(0)
    original = ShapeQuery(shape)
    edited = original.with_feature_weight(0, 0).add_feature([0, 0, 0], "donor", weight=2)
    path = tmp_path / "pharmacophore.sq"
    edited.save(path)
    with pytest.raises(ValueError):
        ShapeSet.load(path)
    restored = ShapeQuery.load(path, mmap=True)
    np.testing.assert_allclose(score(original, shape).color_tanimoto, 1.0, atol=1e-6)
    np.testing.assert_allclose(score(restored, shape).color_tanimoto, 2 / 3, atol=1e-6)
    np.testing.assert_allclose(score(restored, shape).shape_tanimoto, 1.0, atol=1e-6)


def test_exclusions_score_and_push_a_start_out_of_the_pocket(tmp_path):
    shape = _one_atom(0)
    query = ShapeQuery(shape).with_exclusions([[0.6, 0, 0]], [1.5], weights=[1.4])
    path = tmp_path / "pocket.sq"
    query.save(path)
    query = ShapeQuery.load(path)
    initial = score(query, shape)
    kappa = np.pi / (4 * np.pi / (3 * 2.7)) ** (2 / 3)
    factor = (1 - kappa / 1.5**2 * 0.6**2 / 2048) ** 1024
    np.testing.assert_allclose(initial.clash_overlap, 1.4 * factor * shape.self_overlap, rtol=2e-6)

    result = overlay(query, shape, starts="current", clash_weight=1)
    assert result.transform[0, 0, 3] < -0.25
    assert result.clash_overlap[0] < initial.clash_overlap[0]
    fit = _one_atom(result.transform[0, 0, 3])
    rescored = score(query, fit)
    np.testing.assert_allclose(result.clash_overlap, rescored.clash_overlap, rtol=2e-6)
    np.testing.assert_allclose(result.overlap, rescored.overlap, rtol=2e-6)
    np.testing.assert_array_equal(result.best_per_molecule(shape).clash_overlap, result.clash_overlap)

    shard_path = tmp_path / "db.mrocs"
    shape.save(shard_path)
    _, shard = next(overlay_shards(query, [shard_path], scores_only=True, starts="current", clash_weight=1))
    assert shard.transform is None
    np.testing.assert_array_equal(result.clash_overlap, shard.clash_overlap[0])
    with pytest.raises(ValueError):
        overlay(shape, shape, clash_weight=1)


def test_disabled_feature_matches_absent_feature_in_search():
    rng = np.random.default_rng(146)
    pairs = rng.normal(size=(5, 2, 7, 3)) * [3, 1, 0.5]
    query_coords, fit_coords = pairs[-1]
    radii = [1.5] * 7
    plain = ShapeSet.from_arrays(query_coords, radii)
    query = ShapeQuery(plain).add_feature(query_coords.mean(axis=0), 1).with_feature_weight(0, 0)
    fit = ShapeSet.from_arrays(fit_coords, radii, feature_coords=[fit_coords.mean(axis=0)], feature_types=[1])
    expected = overlay(plain, fit, opt_param=0.0)
    actual = overlay(query, fit, opt_param=0.0)
    np.testing.assert_allclose(actual.shape_tanimoto, expected.shape_tanimoto, atol=1e-6)
    np.testing.assert_allclose(actual.transform, expected.transform, atol=1e-6)
