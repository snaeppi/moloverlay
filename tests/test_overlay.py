import itertools

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms, rdShapeAlign
from rdkit.Geometry import Point3D

from conftest import embed, shape_only
from metalrocs import ShapeSet, apply_transform, overlay, overlay_batch, overlay_shards, score
from metalrocs._overlay import _search


@pytest.mark.parametrize("scores_only", [False, True])
@pytest.mark.parametrize("extension", [".mrocs", ".npz"])
def test_overlay_shards_matches_resident_overlay(mols, tmp_path, scores_only, extension):
    queries = ShapeSet.from_rdkit(mols[:2], conf_ids=[0, 0])
    database = ShapeSet.from_rdkit(mols[2:6])
    expected = overlay_batch(queries, database, opt_param=0.5, scores_only=scores_only)
    bounds = (0, 1, 5, len(database))
    slices = [slice(i, j) for i, j in zip(bounds, bounds[1:])]
    paths = [tmp_path / f"{i}{extension}" for i in range(len(slices))]
    for path, part in zip(paths, slices, strict=True):
        database[part].save(path)

    streamed = overlay_shards(
        queries, iter(paths), opt_param=0.5, scores_only=scores_only, mmap=extension == ".mrocs"
    )
    for (shard, scores), part in zip(streamed, slices, strict=True):
        np.testing.assert_array_equal(shard.mol_index, database.mol_index[part])
        np.testing.assert_array_equal(shard.conf_id, database.conf_id[part])
        for name in ("shape_tanimoto", "color_tanimoto", "overlap", "color_overlap", "scaled_color"):
            np.testing.assert_array_equal(getattr(scores, name), getattr(expected, name)[:, part])
        if scores_only:
            assert scores.transform is None
        else:
            np.testing.assert_array_equal(scores.transform, expected.transform[:, part])


def test_overlay_shards_yields_completed_shard_before_load_error(mols, tmp_path):
    query = ShapeSet.from_rdkit(mols[:1], conf_ids=[0])
    path = tmp_path / "query.mrocs"
    query.save(path)
    streamed = overlay_shards(query, [path, tmp_path / "missing.mrocs"])
    _, scores = next(streamed)
    assert scores.shape_tanimoto[0, 0] > 0.999
    with pytest.raises(FileNotFoundError):
        next(streamed)
    assert list(overlay_shards(query, [])) == []


def test_self_overlay_recovers_a_moved_copy(mols):
    rng = np.random.default_rng(7)
    for mol in mols:
        moved = Chem.Mol(mol)
        transform = np.eye(4)
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        transform[:3, :3] = rotation * np.sign(np.linalg.det(rotation))
        transform[:3, 3] = rng.uniform(-5, 5, 3)
        rdMolTransforms.TransformConformer(moved.GetConformer(0), transform)
        result = overlay(ShapeSet.from_rdkit([mol], conf_ids=[0]), ShapeSet.from_rdkit([moved], conf_ids=[0]))
        assert result.shape_tanimoto[0] > 0.999, Chem.MolToSmiles(mol)
        assert result.color_tanimoto[0] > 0.999, Chem.MolToSmiles(mol)


def test_transform_reproduces_the_reported_score(mols):
    database = ShapeSet.from_rdkit(mols)
    colors = rdShapeAlign.ShapeInputOptions()
    for i in range(0, len(mols), 5):
        result = overlay(ShapeSet.from_rdkit([mols[i]], conf_ids=[0]), database)
        for k in range(len(database)):
            moved = Chem.Mol(mols[database.mol_index[k]])
            conf = moved.GetConformer(int(database.conf_id[k]))
            rdMolTransforms.TransformConformer(conf, result.transform[k].astype(np.float64))
            shape, color = rdShapeAlign.ScoreMol(mols[i], moved, colors, colors, 0, conf.GetId())
            assert abs(shape - result.shape_tanimoto[k]) < 1e-3
            assert abs(color - result.color_tanimoto[k]) < 1e-3


def test_shapes_that_never_overlap_score_zero():
    # Every probe atom sits 7 A from the probe's center, beyond the 4.5 A cutoff from any
    # query atom at every start pose. pubchem-align3d prunes every start here.
    probe = Chem.MolFromSmiles("C.C.C.C.C.C.C.C")
    conf = Chem.Conformer(probe.GetNumAtoms())
    for i, corner in enumerate(itertools.product([-4.05, 4.05], repeat=3)):
        conf.SetAtomPosition(i, Point3D(*corner))
    conf.Set3D(True)
    probe.AddConformer(conf)
    result = overlay(ShapeSet.from_rdkit([embed("CC", 1)], conf_ids=[0]), ShapeSet.from_rdkit([probe]))
    assert result.shape_tanimoto.tolist() == [0.0]
    assert np.isfinite(result.transform).all()


def test_search_matches_rdkit_with_colors(mols):
    database = ShapeSet.from_rdkit(mols)
    ours, theirs = [], []
    for i in range(0, len(mols), 3):
        result = overlay(ShapeSet.from_rdkit([mols[i]], conf_ids=[0]), database)
        ours.extend(zip(result.shape_tanimoto, result.color_tanimoto))
        reference = rdShapeAlign.PrepareConformer(mols[i], 0)
        for k in range(len(database)):
            probe = rdShapeAlign.PrepareConformer(mols[database.mol_index[k]], int(database.conf_id[k]))
            theirs.append(rdShapeAlign.AlignShapes(reference, probe)[:2])
    delta = np.array(ours) - np.array(theirs)
    matched = np.abs(delta) < 1e-4
    print(
        f"\n{len(delta)} pairs with colors, {np.mean(np.array(theirs)[:, 1] > 0.01):.1%} with RDKit color above 0.01;"
        f" within 1e-4: shape {matched[:, 0].mean():.1%}, color {matched[:, 1].mean():.1%},"
        f" both {matched.all(axis=1).mean():.1%}; color delta min {delta[:, 1].min():+.5f}, max {delta[:, 1].max():+.5f}"
    )
    assert len(delta) >= 200
    assert matched[:, 0].mean() >= 0.98
    # Color gets a looser bar than shape. float32 rounding flips one of the climb's last
    # accept or stop decisions on some pairs, which moves the pose about 0.01 A. Shape is
    # flat at its optimum and color is not, so color moves by up to 3e-3. Reordering the
    # float32 sums flips a different handful of pairs. docs/design.md has the measurements.
    assert matched[:, 1].mean() >= 0.95
    assert np.mean(np.abs(delta[:, 1]) < 3e-3) >= 0.99


def test_search_is_at_least_as_good_as_rdkit(mols):
    database = ShapeSet.from_rdkit(mols, color=False)
    ours, theirs = [], []
    for i in range(0, len(mols), 3):
        ours.extend(overlay(ShapeSet.from_rdkit([mols[i]], conf_ids=[0], color=False), database).shape_tanimoto)
        reference = rdShapeAlign.PrepareConformer(mols[i], 0, shape_only())
        for k in range(len(database)):
            probe = rdShapeAlign.PrepareConformer(mols[database.mol_index[k]], int(database.conf_id[k]), shape_only())
            theirs.append(rdShapeAlign.AlignShapes(reference, probe)[0])
    delta = np.array(ours) - np.array(theirs)
    matched = np.mean(np.abs(delta) < 1e-4)
    not_worse = np.mean(delta >= -1e-3)
    print(
        f"\n{len(delta)} pairs, ours - RDKit: min {delta.min():+.5f}, median {np.median(delta):+.5f},"
        f" max {delta.max():+.4f}; {matched:.1%} within 1e-4, {not_worse:.1%} at least RDKit - 1e-3"
    )
    assert len(delta) >= 200
    assert matched >= 0.98
    assert not_worse >= 0.99


def test_overlay_batch_matches_single_query_and_mixed_starts(mols):
    mixed_mols = [
        embed("c1ccccc1", 1),
        embed("CCCCCCCCCC(=O)O", 1),
        embed("ClC(Cl)(Cl)Cl", 1),
        embed("CC(=O)Oc1ccccc1C(=O)O", 2),
    ]
    for use_color in (True, False):
        queries = ShapeSet.from_rdkit(mixed_mols, color=use_color)
        database = ShapeSet.from_rdkit(mols[:6], color=use_color)
        assert queries.degenerate_axes.any() and (~queries.degenerate_axes).any()

        one_q = ShapeSet.from_rdkit([mixed_mols[0]], conf_ids=[0], color=use_color)
        one_batch = overlay_batch(one_q, database)
        assert one_batch.shape_tanimoto.shape == (1, len(database))
        assert one_batch.transform.shape == (1, len(database), 4, 4)

        batch = overlay_batch(queries, database)
        assert batch.shape_tanimoto.shape == (len(queries), len(database))
        assert batch.color_tanimoto.shape == (len(queries), len(database))
        assert batch.overlap.shape == (len(queries), len(database))
        assert batch.transform.shape == (len(queries), len(database), 4, 4)

        for q in range(len(queries)):
            q_mol = mixed_mols[int(queries.mol_index[q])]
            q_cid = int(queries.conf_id[q])
            single = overlay(ShapeSet.from_rdkit([q_mol], conf_ids=[q_cid], color=use_color), database)
            np.testing.assert_allclose(batch.shape_tanimoto[q], single.shape_tanimoto, atol=1e-6)
            np.testing.assert_allclose(batch.color_tanimoto[q], single.color_tanimoto, atol=1e-6)
            np.testing.assert_allclose(batch.overlap[q], single.overlap, atol=1e-5)
            np.testing.assert_allclose(batch.transform[q], single.transform, atol=1e-5)


def _assert_rdkit_batch_parity(mols, query_indices, database, batch, opt_param: float, score_stride: int = 1):
    colors = rdShapeAlign.ShapeInputOptions()
    theirs = []
    for row, qi in enumerate(query_indices):
        reference = rdShapeAlign.PrepareConformer(mols[qi], 0)
        for k in range(len(database)):
            j, cid = int(database.mol_index[k]), int(database.conf_id[k])
            if k % score_stride == 0:
                moved = apply_transform(mols[j], batch.transform[row, k], conf_id=cid, copy=True)
                shape, color = rdShapeAlign.ScoreMol(mols[qi], moved, colors, colors, 0, cid)
                assert abs(shape - batch.shape_tanimoto[row, k]) < 1e-3
                assert abs(color - batch.color_tanimoto[row, k]) < 1e-3
            probe = rdShapeAlign.PrepareConformer(mols[j], cid)
            theirs.append(rdShapeAlign.AlignShapes(reference, probe, opt_param=opt_param)[:2])

    ours = np.column_stack([batch.shape_tanimoto.ravel(), batch.color_tanimoto.ravel()])
    delta = ours - np.array(theirs)
    matched = np.abs(delta) < 1e-4
    assert matched[:, 0].mean() >= 0.98
    assert matched[:, 1].mean() >= 0.95
    assert np.mean(np.abs(delta[:, 1]) < 3e-3) >= 0.99


def test_overlay_batch_transforms_and_rdkit_parity(mols):
    query_indices = list(range(0, len(mols), 3))
    queries = ShapeSet.from_rdkit([mols[i] for i in query_indices], conf_ids=[0] * len(query_indices))
    database = ShapeSet.from_rdkit(mols)
    batch = overlay_batch(queries, database)
    assert batch.shape_tanimoto.shape == (len(query_indices), len(database))
    _assert_rdkit_batch_parity(mols, query_indices, database, batch, opt_param=1.0, score_stride=1)


@pytest.mark.parametrize("pre,post", [(0, 0), (0, 4), (2, 0), (2, 4)])
def test_optimizer_iteration_limits(mols, pre, post, tmp_path):
    ref, fit = mols[:2]
    query = ShapeSet.from_rdkit([ref], conf_ids=[0])
    database = ShapeSet.from_rdkit([fit], conf_ids=[0])
    path = tmp_path / "fit.mrocs"
    database.save(path)
    options = {"max_preiters": pre, "max_postiters": post}
    expected = rdShapeAlign.AlignShapes(
        rdShapeAlign.PrepareConformer(ref, 0), rdShapeAlign.PrepareConformer(fit, 0), 1.0, pre, post
    )[:2]
    single = overlay(query, database, **options)
    np.testing.assert_allclose([single.shape_tanimoto[0], single.color_tanimoto[0]], expected, atol=1e-4)
    _, shard = next(overlay_shards(query, [path], **options))
    np.testing.assert_array_equal(single.transform, shard.transform[0])


@pytest.mark.parametrize("pre,post", [(-1, 0), (0, -1), (True, 1), (0, 2.5), (2**32 - 1, 1)])
def test_invalid_optimizer_iterations(mols, pre, post):
    query = ShapeSet.from_rdkit(mols[:1], conf_ids=[0])
    with pytest.raises(ValueError):
        overlay_batch(query, query, max_preiters=pre, max_postiters=post)


def test_input_pose_refinement_and_per_pair_starts():
    coords = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]])
    radii = [1.5, 1.7, 1.6, 1.4]
    query = ShapeSet.from_arrays(coords, radii)
    database = ShapeSet.from_arrays(coords + [1, -0.5, 0.5], radii)
    current = overlay(query, database, starts="current", max_preiters=0, max_postiters=0)
    np.testing.assert_allclose(current.transform[0], np.eye(4), atol=1e-6)
    np.testing.assert_allclose(current.overlap, score(query, database).overlap, rtol=1e-6)
    assert overlay(query, database, starts="current").shape_tanimoto[0] > 0.99

    rotation = np.diag([-1, -1, 1])
    rotated = ShapeSet.from_arrays(coords @ rotation + [30, 2, 1], radii)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = [30, 2, -1]
    poses = np.broadcast_to(np.eye(4), (1, 1, 17, 4, 4)).copy()
    poses[0, 0, -1] = transform
    result = overlay_batch(query, rotated, initial_poses=poses, max_preiters=0, max_postiters=0)
    np.testing.assert_allclose(result.shape_tanimoto, 1, atol=1e-6)
    np.testing.assert_allclose(result.transform[0, 0], transform, atol=3e-6)
    with pytest.raises(ValueError):
        overlay(query, rotated, initial_poses=np.diag([-1, 1, 1, 1]))


def test_unrefined_starts_preserve_input_transform_far_from_origin():
    coords = np.array([[0, 0, 0], [1.2, 0, 0], [0, 2.3, 0], [0, 0, 3.6]]) + 1e7
    radii = [1.6] * len(coords)
    query = ShapeSet.from_arrays(coords, radii)
    database = ShapeSet.from_arrays(coords + [1.5, -0.5, 0.25], radii)
    limits = {"max_preiters": 0, "max_postiters": 0}
    current = overlay(query, database, starts="current", **limits)
    np.testing.assert_array_equal(current.transform[0], np.eye(4))

    initial = np.eye(4)
    initial[:3, 3] = [-1.5, 0.5, -0.25]
    supplied = overlay(query, database, initial_poses=initial, **limits)
    np.testing.assert_array_equal(supplied.transform[0], initial)


def test_explicit_start_score_preserves_small_translation_at_large_origin():
    pose = np.eye(4)
    pose[0, 3] = 0.5
    limits = {"max_preiters": 0, "max_postiters": 0}
    near = ShapeSet.from_arrays([[0, 0, 0]], [1.5])
    far = ShapeSet.from_arrays([[1e7, 0, 0]], [1.5])
    expected = score(near, ShapeSet.from_arrays([[0.5, 0, 0]], [1.5]))
    actual = overlay(far, far, initial_poses=pose, **limits)
    np.testing.assert_allclose(actual.shape_tanimoto, expected.shape_tanimoto, atol=1e-6)
    np.testing.assert_array_equal(actual.transform[0], pose)


@pytest.mark.parametrize("starts", ["atoms", "features", "rings"])
def test_fragment_starts_reach_an_off_center_query_pocket(starts):
    xyz = [[-9, 0, 0], [9, 0, 0]]
    query = ShapeSet.from_arrays(xyz, [1.5, 1.5], feature_coords=xyz, feature_types=[3, 3])
    fragment = ShapeSet.from_arrays([[2, 2, 2]], [1.5])
    assert overlay(query, fragment).shape_tanimoto[0] == 0
    result = overlay(query, fragment, starts=starts)
    np.testing.assert_allclose(result.shape_tanimoto, 0.5, atol=1e-6)
    assert abs(abs((result.transform[0] @ [2, 2, 2, 1])[0]) - 9) < 1e-5


def test_best_per_molecule_and_apply_transform(mols):
    database = ShapeSet.from_rdkit(mols)
    q = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    scores = overlay(q, database)
    np.testing.assert_allclose(
        scores.combo, scores.shape_tanimoto + scores.color_tanimoto, rtol=1e-6
    )

    for by, attr in (("combo", "combo"), ("shape", "shape_tanimoto"), ("color", "color_tanimoto")):
        best = scores.best_per_molecule(database, by=by)
        metric = getattr(scores, attr)
        assert best.mol_index.tolist() == list(range(len(mols)))
        for m in range(len(mols)):
            rows = np.flatnonzero(database.mol_index == m)
            expected_k = int(rows[np.argmax(metric[rows])])
            assert int(best.conf_index[m]) == expected_k
            assert int(best.conf_id[m]) == int(database.conf_id[expected_k])
            assert best.shape_tanimoto[m] == scores.shape_tanimoto[expected_k]
            assert best.color_tanimoto[m] == scores.color_tanimoto[expected_k]

    colors = rdShapeAlign.ShapeInputOptions()
    best_combo = scores.best_per_molecule(database, by="combo")
    for m in range(0, len(mols), 4):
        orig_pos = mols[m].GetConformer(int(best_combo.conf_id[m])).GetPositions().copy()
        moved = apply_transform(
            mols[m], best_combo.transform[m], conf_id=int(best_combo.conf_id[m]), copy=True
        )
        np.testing.assert_array_equal(
            mols[m].GetConformer(int(best_combo.conf_id[m])).GetPositions(), orig_pos
        )
        shape, color = rdShapeAlign.ScoreMol(
            mols[0], moved, colors, colors, 0, int(best_combo.conf_id[m])
        )
        assert abs(shape - best_combo.shape_tanimoto[m]) < 1e-3
        assert abs(color - best_combo.color_tanimoto[m]) < 1e-3

    in_place = Chem.Mol(mols[1])
    returned = apply_transform(
        in_place, best_combo.transform[1], conf_id=int(best_combo.conf_id[1]), copy=False
    )
    assert returned is in_place
    shape, color = rdShapeAlign.ScoreMol(
        mols[0], in_place, colors, colors, 0, int(best_combo.conf_id[1])
    )
    assert abs(shape - best_combo.shape_tanimoto[1]) < 1e-3

    queries = ShapeSet.from_rdkit(mols[:3], conf_ids=[0, 0, 0])
    batch = overlay_batch(queries, database)
    batch_best = batch.best_per_molecule(database, by="combo")
    assert batch_best.shape_tanimoto.shape == (3, len(mols))
    assert batch_best.transform.shape == (3, len(mols), 4, 4)
    for qi in range(3):
        ref = overlay(ShapeSet.from_rdkit([mols[qi]], conf_ids=[0]), database).best_per_molecule(
            database, by="combo"
        )
        np.testing.assert_allclose(batch_best.shape_tanimoto[qi], ref.shape_tanimoto, atol=1e-6)
        np.testing.assert_allclose(batch_best.color_tanimoto[qi], ref.color_tanimoto, atol=1e-6)

    gapped = database[np.array([10, 0, 1, 0, 11])]
    gapped_best = overlay(q, gapped).best_per_molecule(gapped, by="combo")
    assert gapped_best.mol_index.tolist() == [0, 3]
    assert int(gapped_best.conf_index[0]) == 1

    with pytest.raises(ValueError):
        scores.best_per_molecule(database, by="invalid")
    with pytest.raises(ValueError):
        scores.best_per_molecule(database[:5])
    with pytest.raises(ValueError):
        apply_transform(mols[0], np.eye(3))
    with pytest.raises(ValueError):
        apply_transform(mols[0], np.full((4, 4), np.nan))


@pytest.mark.parametrize("opt_param", [0.5, 0.0])
def test_opt_param_matches_rdkit(mols, opt_param):
    query_indices = list(range(0, len(mols), 3))
    queries = ShapeSet.from_rdkit(
        [mols[i] for i in query_indices], conf_ids=[0] * len(query_indices)
    )
    database = ShapeSet.from_rdkit(mols)
    baseline = overlay_batch(queries, database, opt_param=1.0)
    batch = overlay_batch(queries, database, opt_param=opt_param)

    single = overlay(ShapeSet.from_rdkit([mols[0]], conf_ids=[0]), database, opt_param=opt_param)
    np.testing.assert_allclose(batch.shape_tanimoto[0], single.shape_tanimoto, atol=1e-6)
    np.testing.assert_allclose(batch.color_tanimoto[0], single.color_tanimoto, atol=1e-6)

    changed = (np.abs(batch.shape_tanimoto - baseline.shape_tanimoto) > 1e-4) | (
        np.abs(batch.color_tanimoto - baseline.color_tanimoto) > 1e-4
    )
    assert int(np.sum(changed)) > 200
    _assert_rdkit_batch_parity(mols, query_indices, database, batch, opt_param=opt_param, score_stride=4)


def test_opt_param_disjoint_features_and_validation(mols):
    benzene = ShapeSet.from_rdkit([embed("c1ccccc1", 1)])
    ethanol = ShapeSet.from_rdkit([embed("CCO", 1)])
    disjoint_1 = overlay(benzene, ethanol, opt_param=1.0)
    disjoint_0 = overlay(benzene, ethanol, opt_param=0.0)
    np.testing.assert_allclose(disjoint_0.shape_tanimoto, disjoint_1.shape_tanimoto, atol=1e-6)
    assert disjoint_0.color_tanimoto.tolist() == [0.0]

    q_nc = ShapeSet.from_rdkit([mols[0]], conf_ids=[0], color=False)
    db_nc = ShapeSet.from_rdkit(mols[:5], color=False)
    nc_1 = overlay_batch(q_nc, db_nc, opt_param=1.0)
    nc_0 = overlay_batch(q_nc, db_nc, opt_param=0.0)
    np.testing.assert_allclose(nc_0.shape_tanimoto, nc_1.shape_tanimoto, atol=1e-6)

    q = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    for bad in (-0.1, 1.1, float("nan"), float("inf"), True, np.bool_(True), "bad"):
        with pytest.raises(ValueError):
            overlay(q, db_nc, opt_param=bad)
        with pytest.raises(ValueError):
            overlay_batch(q, db_nc, opt_param=bad)


def test_opt_param_zero_positive_tie_matches_rdkit():
    mol = Chem.MolFromSmiles("CCOCC")
    conf = Chem.Conformer(mol.GetNumAtoms())
    pts = [
        (-2.2, 0.8, 0.4),
        (-1.1, -0.3, -0.5),
        (0.0, 0.0, 0.0),
        (1.1, 0.3, 0.5),
        (2.2, -0.8, -0.4),
    ]
    for i, p in enumerate(pts):
        conf.SetAtomPosition(i, Point3D(*p))
    mol.AddConformer(conf, assignId=True)

    rng = np.random.default_rng(0)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot *= np.sign(np.linalg.det(rot))
    xform = np.eye(4)
    xform[:3, :3] = rot
    moved = Chem.Mol(mol)
    rdMolTransforms.TransformConformer(moved.GetConformer(0), xform)

    opts = rdShapeAlign.ShapeInputOptions()
    rd_shape, rd_color, _ = rdShapeAlign.AlignShapes(
        rdShapeAlign.PrepareConformer(mol, 0, opts),
        rdShapeAlign.PrepareConformer(moved, 0, opts),
        opt_param=0.0,
    )
    res = overlay(
        ShapeSet.from_rdkit([mol], conf_ids=[0]),
        ShapeSet.from_rdkit([moved], conf_ids=[0]),
        opt_param=0.0,
    )
    assert abs(float(res.color_tanimoto[0]) - rd_color) < 1e-4
    assert abs(float(res.shape_tanimoto[0]) - rd_shape) < 1e-4


def test_overlay_and_batch_scores_only(mols):
    database = ShapeSet.from_rdkit(mols)
    query = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    queries = ShapeSet.from_rdkit(mols[:4], conf_ids=[0] * 4)

    for opt_param in (0.0, 0.5, 1.0):
        full_single = overlay(query, database, opt_param=opt_param)
        lean_single = overlay(query, database, opt_param=opt_param, scores_only=True)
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

        full_batch = overlay_batch(queries, database, opt_param=opt_param)
        lean_batch = overlay_batch(queries, database, opt_param=opt_param, scores_only=True)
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


def _translate_mol(mol: Chem.Mol, offset: tuple[float, float, float]) -> Chem.Mol:
    moved = Chem.Mol(mol)
    xform = np.eye(4)
    xform[:3, 3] = offset
    for conf in moved.GetConformers():
        rdMolTransforms.TransformConformer(conf, xform)
    return moved


def test_far_from_origin_score_and_overlay(mols):
    shift = (500.0, -400.0, 300.0)
    q_far = _translate_mol(mols[0], shift)
    d0_same = _translate_mol(mols[0], shift)
    d1_same = _translate_mol(mols[1], shift)
    colors = rdShapeAlign.ShapeInputOptions()

    q_set = ShapeSet.from_rdkit([q_far], conf_ids=[0])
    scored = score(q_set, ShapeSet.from_rdkit([d0_same, d1_same], conf_ids=[0, 0]))
    for idx, db_mol in enumerate((d0_same, d1_same)):
        ref_shape, ref_color = rdShapeAlign.ScoreMol(q_far, db_mol, colors, colors, 0, 0)
        assert abs(scored.shape_tanimoto[idx] - ref_shape) < 1e-3
        assert abs(scored.color_tanimoto[idx] - ref_color) < 1e-3

    same_res = overlay(q_set, ShapeSet.from_rdkit([d0_same], conf_ids=[0]))
    assert same_res.shape_tanimoto[0] > 0.999
    assert same_res.color_tanimoto[0] > 0.999
    same_aligned = apply_transform(d0_same, same_res.transform[0], conf_id=0)
    same_ref_shape, same_ref_color = rdShapeAlign.ScoreMol(q_far, same_aligned, colors, colors, 0, 0)
    assert abs(same_res.shape_tanimoto[0] - same_ref_shape) < 1e-3
    assert abs(same_res.color_tanimoto[0] - same_ref_color) < 1e-3

    d0_origin = Chem.Mol(mols[0])
    d1_shifted = _translate_mol(mols[1], (-250.0, 150.0, -100.0))
    res = overlay(q_set, ShapeSet.from_rdkit([d0_origin, d1_shifted], conf_ids=[0, 0]))
    assert res.shape_tanimoto[0] > 0.999
    assert res.color_tanimoto[0] > 0.999
    for idx, db_mol in enumerate((d0_origin, d1_shifted)):
        aligned = apply_transform(db_mol, res.transform[idx], conf_id=0)
        ref_shape, ref_color = rdShapeAlign.ScoreMol(q_far, aligned, colors, colors, 0, 0)
        assert abs(res.shape_tanimoto[idx] - ref_shape) < 1e-3
        assert abs(res.color_tanimoto[idx] - ref_color) < 1e-3

    huge_shift = (1e7, -1e7, 1e7)
    rng = np.random.default_rng(11)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot *= np.sign(np.linalg.det(rot))
    rot_xform = np.eye(4)
    rot_xform[:3, :3] = rot

    q_orig = Chem.Mol(mols[0])
    db_orig = Chem.Mol(mols[0])
    rdMolTransforms.TransformConformer(db_orig.GetConformer(0), rot_xform)
    q_orig_set = ShapeSet.from_rdkit([q_orig], conf_ids=[0])
    db_orig_set = ShapeSet.from_rdkit([db_orig], conf_ids=[0])
    origin_res = overlay(q_orig_set, db_orig_set)

    q_huge = _translate_mol(q_orig, huge_shift)
    db_huge = _translate_mol(db_orig, huge_shift)
    q_huge_set = ShapeSet.from_rdkit([q_huge], conf_ids=[0])
    db_huge_set = ShapeSet.from_rdkit([db_huge], conf_ids=[0])
    huge_res = overlay(q_huge_set, db_huge_set)
    assert huge_res.shape_tanimoto[0] > 0.999

    heavy = [a.GetIdx() for a in mols[0].GetAtoms() if a.GetAtomicNum() > 1]
    q_heavy = q_huge.GetConformer(0).GetPositions()[heavy]
    got_aligned = (
        apply_transform(db_huge, huge_res.transform[0], conf_id=0)
        .GetConformer(0)
        .GetPositions()[heavy]
    )
    got_rmsd = float(np.sqrt(np.mean(np.sum((got_aligned - q_heavy) ** 2, axis=1))))

    p_origin = (
        np.linalg.inv(q_orig_set.frame[0].astype(np.float64))
        @ origin_res.transform[0].astype(np.float64)
        @ db_orig_set.frame[0].astype(np.float64)
    )
    qf = q_huge_set.frame[0].astype(np.float64)
    df = db_huge_set.frame[0].astype(np.float64)
    f64_xform = (qf @ p_origin @ np.linalg.inv(df)).astype(np.float32)
    ref_aligned = (
        apply_transform(db_huge, f64_xform, conf_id=0).GetConformer(0).GetPositions()[heavy]
    )
    ref_rmsd = float(np.sqrt(np.mean(np.sum((ref_aligned - q_heavy) ** 2, axis=1))))
    assert got_rmsd < 0.75
    assert abs(got_rmsd - ref_rmsd) < 0.15


def test_large_batch_scores_only(mols):
    base = ShapeSet.from_rdkit(mols, conf_ids=[0] * len(mols))
    q_repeats = (50 + len(base) - 1) // len(base)
    d_repeats = (2000 + len(base) - 1) // len(base)
    queries = ShapeSet.concat([base] * q_repeats, reindex_molecules=True)[:50]
    database = ShapeSet.concat([base] * d_repeats, reindex_molecules=True)[:2000]
    assert len(queries) == 50
    assert len(database) == 2000

    batch = overlay_batch(queries, database, scores_only=True)
    assert batch.transform is None
    assert batch.shape_tanimoto.shape == (50, 2000)
    assert batch.color_tanimoto.shape == (50, 2000)
    assert batch.overlap.shape == (50, 2000)
    assert np.all(np.isfinite(batch.shape_tanimoto))
    assert np.all((batch.shape_tanimoto >= 0.0) & (batch.shape_tanimoto <= 1.0))
    assert np.all(np.isfinite(batch.color_tanimoto))
    assert np.all((batch.color_tanimoto >= 0.0) & (batch.color_tanimoto <= 1.0))

    for row in (0, 17):
        ref = overlay(queries[row], database, scores_only=True)
        np.testing.assert_array_equal(batch.shape_tanimoto[row], ref.shape_tanimoto)
        np.testing.assert_array_equal(batch.color_tanimoto[row], ref.color_tanimoto)
        np.testing.assert_array_equal(batch.overlap[row], ref.overlap)


def test_search_telemetry(mols):
    query = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    database = ShapeSet.from_rdkit(mols[:4], conf_ids=[0] * 4)
    overlap, color, transform, evaluations, steps = _search(query, database)
    ref = overlay(query, database)
    assert overlap.shape == (len(database),)
    assert color.shape == (len(database),)
    assert transform.shape == (len(database), 4, 4)
    assert np.all(np.isfinite(overlap))
    assert np.all(np.isfinite(color))
    assert np.all(np.isfinite(transform))
    np.testing.assert_array_equal(overlap, ref.overlap)
    np.testing.assert_array_equal(color, ref.color_tanimoto)
    np.testing.assert_array_equal(transform, ref.transform)
    assert np.all(evaluations > 0)
    assert np.all(steps > 0)


def test_chunked_and_parallel_multi_batch_starts_exactness_and_tiling():
    rng = np.random.default_rng(2026)
    small_q = ShapeSet.from_arrays(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [1.5, 1.5],
        feature_coords=[[0.0, 0.0, 0.0]],
        feature_types=[3],
    )
    large_coords = rng.uniform(-12.0, 12.0, size=(38, 3))
    large_q = ShapeSet.from_arrays(
        large_coords,
        np.full(38, 1.5),
        feature_coords=large_coords[:20],
        feature_types=[1 if i % 2 == 0 else 3 for i in range(20)],
    )
    queries = ShapeSet.concat([small_q, large_q], reindex_molecules=True)
    frag_coords = large_coords[-1] + np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.4, 0.0]])
    fragment = ShapeSet.from_arrays(
        frag_coords,
        [1.5, 1.5, 1.5],
        feature_coords=[large_coords[-1]],
        feature_types=[3],
    )

    for mode in ("atoms", "features", "rings"):
        batch = overlay_batch(queries, fragment, starts=mode, opt_param=0.5)
        for qi in range(len(queries)):
            single = overlay(queries[qi], fragment, starts=mode, opt_param=0.5)
            np.testing.assert_array_equal(batch.shape_tanimoto[qi], single.shape_tanimoto)
            np.testing.assert_array_equal(batch.color_tanimoto[qi], single.color_tanimoto)
            np.testing.assert_array_equal(batch.overlap[qi], single.overlap)
            np.testing.assert_array_equal(batch.transform[qi], single.transform)

    poses = np.broadcast_to(np.eye(4), (1, 1, 160, 4, 4)).copy()
    poses[0, 0, :, :3, 3] = rng.uniform(-15.0, 15.0, size=(160, 3))
    poses[0, 0, 143, :3, 3] = 0.0
    many_starts = overlay_batch(large_q, large_q, initial_poses=poses, max_preiters=0, max_postiters=0)
    np.testing.assert_allclose(many_starts.shape_tanimoto, 1.0, atol=1e-6)
    np.testing.assert_allclose(many_starts.transform[0, 0], np.eye(4), atol=1e-6)

    large_db = ShapeSet.concat([fragment] * 2000, reindex_molecules=True)
    tiled = overlay(large_q, large_db, starts="atoms", max_preiters=2, max_postiters=4, scores_only=True)
    ref = overlay(large_q, fragment, starts="atoms", max_preiters=2, max_postiters=4, scores_only=True)
    assert tiled.shape_tanimoto.shape == (2000,)
    np.testing.assert_array_equal(tiled.shape_tanimoto, np.full(2000, ref.shape_tanimoto[0]))
    np.testing.assert_array_equal(tiled.color_tanimoto, np.full(2000, ref.color_tanimoto[0]))

    four_atom_q = ShapeSet.from_arrays(large_coords[:4], np.full(4, 1.5))
    many_db = ShapeSet.concat([fragment] * 15000, reindex_molecules=True)
    tiled_single_slice = overlay(
        four_atom_q, many_db, starts="atoms", max_preiters=1, max_postiters=1, scores_only=True
    )
    ref_single_slice = overlay(
        four_atom_q, fragment, starts="atoms", max_preiters=1, max_postiters=1, scores_only=True
    )
    np.testing.assert_array_equal(
        tiled_single_slice.shape_tanimoto, np.full(15000, ref_single_slice.shape_tanimoto[0])
    )

    pair_poses = np.broadcast_to(np.eye(4), (2, 3, 25, 4, 4)).copy()
    pair_poses[:, :, :, :3, 3] = rng.uniform(-12.0, 12.0, size=(2, 3, 25, 3))
    pair_poses[0, 1, 22, :3, 3] = 0.0
    pair_poses[1, 2, 19, :3, 3] = 0.0
    db3 = ShapeSet.concat([small_q, small_q, large_q], reindex_molecules=True)
    pair_res = overlay_batch(queries, db3, initial_poses=pair_poses, max_preiters=0, max_postiters=0)
    np.testing.assert_allclose(pair_res.shape_tanimoto[0, 1], 1.0, atol=1e-6)
    np.testing.assert_allclose(pair_res.transform[0, 1], np.eye(4), atol=1e-6)
    np.testing.assert_allclose(pair_res.shape_tanimoto[1, 2], 1.0, atol=1e-6)
    np.testing.assert_allclose(pair_res.transform[1, 2], np.eye(4), atol=1e-6)


@pytest.mark.parametrize("gaussian", ["pubchem", "exact"])
@pytest.mark.parametrize("opt_param", [0.5, 0.0])
def test_color_gradient_climb_aligns_shape_symmetric_pharmacophores(gaussian, opt_param):
    from metalrocs import ColorForceField, ShapeQuery

    atoms = np.array([[0.0, 0.0, 0.0]])
    radii = [1.7]
    q_feats = np.array([[1.6, 0.0, 0.0], [0.0, 1.6, 0.0]])
    theta = np.deg2rad(35.0)
    rot_z = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    f_feats = q_feats @ rot_z.T

    for ff in (None, ColorForceField.mills_dean()):
        q_types = [1, 2] if ff is None else [1, 6]
        f_weights = None if ff is None else [1.4, 0.8]
        f_radii = None if ff is None else [1.1, 1.35]
        q_set = ShapeSet.from_arrays(
            atoms, radii, feature_coords=q_feats, feature_types=q_types,
            feature_weights=f_weights, feature_radii=f_radii,
            force_field=ff, gaussian=gaussian,
        )
        f_set = ShapeSet.from_arrays(
            atoms, radii, feature_coords=f_feats, feature_types=q_types,
            feature_weights=f_weights, feature_radii=f_radii,
            force_field=ff, gaussian=gaussian,
        )

        shape_only_climb = overlay(
            q_set, f_set, starts="current", opt_param=opt_param, color_gradient=False
        )
        joint_climb = overlay(
            q_set, f_set, starts="current", opt_param=opt_param, color_gradient=True
        )
        assert shape_only_climb.color_tanimoto[0] < 0.7
        assert joint_climb.color_tanimoto[0] > 0.995
        assert joint_climb.shape_tanimoto[0] > 0.995

        tf = joint_climb.transform[0].astype(np.float64)
        moved_atoms = atoms @ tf[:3, :3].T + tf[:3, 3]
        moved_feats = f_feats @ tf[:3, :3].T + tf[:3, 3]
        moved_set = ShapeSet.from_arrays(
            moved_atoms, radii, feature_coords=moved_feats, feature_types=q_types,
            feature_weights=f_weights, feature_radii=f_radii,
            force_field=ff, gaussian=gaussian,
        )
        rescored = score(q_set, moved_set)
        np.testing.assert_allclose(joint_climb.shape_tanimoto, rescored.shape_tanimoto, atol=1e-4)
        np.testing.assert_allclose(joint_climb.color_tanimoto, rescored.color_tanimoto, atol=1e-4)
        np.testing.assert_allclose(joint_climb.overlap, rescored.overlap, rtol=1e-4)
        np.testing.assert_allclose(joint_climb.color_overlap, rescored.color_overlap, rtol=1e-4)

        lean = overlay(
            q_set, f_set, starts="current", opt_param=opt_param,
            color_gradient=True, scores_only=True,
        )
        assert lean.transform is None
        np.testing.assert_array_equal(lean.shape_tanimoto, joint_climb.shape_tanimoto)
        np.testing.assert_array_equal(lean.color_tanimoto, joint_climb.color_tanimoto)

    q_excl = ShapeQuery(
        ShapeSet.from_arrays(atoms, radii, feature_coords=q_feats, feature_types=[1, 2], gaussian=gaussian)
    ).with_exclusions([[0.8, 0.0, 0.0]], [1.5], weights=[0.5])
    f_plain = ShapeSet.from_arrays(atoms, radii, feature_coords=f_feats, feature_types=[1, 2], gaussian=gaussian)
    with_clash = overlay(
        q_excl, f_plain, starts="current", opt_param=opt_param, clash_weight=0.5, color_gradient=True
    )
    tf = with_clash.transform[0].astype(np.float64)
    rescored_clash = score(
        q_excl,
        ShapeSet.from_arrays(
            atoms @ tf[:3, :3].T + tf[:3, 3], radii,
            feature_coords=f_feats @ tf[:3, :3].T + tf[:3, 3], feature_types=[1, 2],
            gaussian=gaussian,
        ),
    )
    np.testing.assert_allclose(with_clash.overlap, rescored_clash.overlap, rtol=1e-4)
    np.testing.assert_allclose(with_clash.color_overlap, rescored_clash.color_overlap, rtol=1e-4)
    np.testing.assert_allclose(with_clash.clash_overlap, rescored_clash.clash_overlap, rtol=1e-4)


def test_color_gradient_edge_cases_and_validation(mols, tmp_path):
    from metalrocs import screen

    q = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    db = ShapeSet.from_rdkit(mols[:5], conf_ids=[0] * 5)

    same_opt1 = overlay(q, db, opt_param=1.0, color_gradient=True)
    base_opt1 = overlay(q, db, opt_param=1.0, color_gradient=False)
    np.testing.assert_array_equal(same_opt1.shape_tanimoto, base_opt1.shape_tanimoto)
    np.testing.assert_array_equal(same_opt1.color_tanimoto, base_opt1.color_tanimoto)
    np.testing.assert_array_equal(same_opt1.transform, base_opt1.transform)

    benzene = ShapeSet.from_rdkit([embed("c1ccccc1", 1)])
    ethanol = ShapeSet.from_rdkit([embed("CCO", 1)])
    disjoint_cg = overlay(benzene, ethanol, opt_param=0.5, color_gradient=True)
    disjoint_base = overlay(benzene, ethanol, opt_param=0.5, color_gradient=False)
    np.testing.assert_array_equal(disjoint_cg.shape_tanimoto, disjoint_base.shape_tanimoto)
    assert disjoint_cg.color_tanimoto.tolist() == [0.0]

    shard_path = tmp_path / "db.mrocs"
    db.save(shard_path)
    expected = overlay(q, db, opt_param=0.5, color_gradient=True)
    _, sharded = next(overlay_shards(q, [shard_path], opt_param=0.5, color_gradient=True))
    np.testing.assert_array_equal(sharded.shape_tanimoto[0], expected.shape_tanimoto)
    np.testing.assert_array_equal(sharded.color_tanimoto[0], expected.color_tanimoto)

    hits = screen(q, db, top_k=5, opt_param=0.5, color_gradient=True, transforms=True)
    top = hits[0]
    np.testing.assert_allclose(top.shape_tanimoto, expected.shape_tanimoto[top.conf_index], atol=1e-6)
    np.testing.assert_allclose(top.color_tanimoto, expected.color_tanimoto[top.conf_index], atol=1e-6)
    np.testing.assert_allclose(top.transform, expected.transform[top.conf_index], atol=1e-6)

    for bad in ("true", 1, None):
        with pytest.raises(ValueError, match="color_gradient"):
            overlay(q, db, color_gradient=bad)
        with pytest.raises(ValueError, match="color_gradient"):
            screen(q, db, color_gradient=bad)


@pytest.mark.parametrize("starts", ["inertial", "current", "atoms", "features", "rings"])
@pytest.mark.parametrize("opt_param", [1.0, 0.5, 0.0])
def test_specialized_starts_and_opt_param_transform_consistency(mols, starts, opt_param):
    query = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    database = ShapeSet.from_rdkit(mols[:3], conf_ids=[0, 0, 0])
    colors = rdShapeAlign.ShapeInputOptions()

    res = overlay(query, database, starts=starts, opt_param=opt_param)
    lean = overlay(query, database, starts=starts, opt_param=opt_param, scores_only=True)
    assert lean.transform is None
    np.testing.assert_array_equal(lean.shape_tanimoto, res.shape_tanimoto)
    np.testing.assert_array_equal(lean.color_tanimoto, res.color_tanimoto)
    np.testing.assert_array_equal(lean.overlap, res.overlap)

    for idx in range(len(database)):
        aligned = apply_transform(mols[idx], res.transform[idx], conf_id=0)
        ref_shape, ref_color = rdShapeAlign.ScoreMol(mols[0], aligned, colors, colors, 0, 0)
        assert abs(float(res.shape_tanimoto[idx]) - ref_shape) < 1e-3
        assert abs(float(res.color_tanimoto[idx]) - ref_color) < 1e-3
        if starts == "inertial":
            ref_in = rdShapeAlign.PrepareConformer(mols[0], 0)
            probe_in = rdShapeAlign.PrepareConformer(mols[idx], 0)
            rdkit_shape, rdkit_color = rdShapeAlign.AlignShapes(
                ref_in, probe_in, opt_param=opt_param
            )[:2]
            assert abs(float(res.shape_tanimoto[idx]) - rdkit_shape) < 1e-3
            assert abs(float(res.color_tanimoto[idx]) - rdkit_color) < 3e-3


def test_specialized_pipeline_cross_key_invariants(mols):
    from metalrocs import ShapeQuery

    benzene = ShapeSet.from_rdkit([embed("c1ccccc1", 1)])
    ethanol = ShapeSet.from_rdkit([embed("CCO", 1)])
    opt1 = overlay(benzene, ethanol, opt_param=1.0)
    opt05 = overlay(benzene, ethanol, opt_param=0.5)
    np.testing.assert_array_equal(opt1.shape_tanimoto, opt05.shape_tanimoto)
    np.testing.assert_array_equal(opt1.color_tanimoto, opt05.color_tanimoto)
    np.testing.assert_array_equal(opt1.overlap, opt05.overlap)
    np.testing.assert_array_equal(opt1.transform, opt05.transform)

    q_exact = ShapeSet.from_rdkit([mols[0]], conf_ids=[0], gaussian="exact")
    db_exact = ShapeSet.from_rdkit(mols[:2], conf_ids=[0, 0], gaussian="exact")
    exact_res = overlay(q_exact, db_exact, starts="atoms", opt_param=0.5)
    for idx in range(len(db_exact)):
        moved = apply_transform(mols[idx], exact_res.transform[idx], conf_id=0)
        rescored = score(q_exact, ShapeSet.from_rdkit([moved], conf_ids=[0], gaussian="exact"))
        np.testing.assert_allclose(exact_res.shape_tanimoto[idx], rescored.shape_tanimoto[0], atol=1e-4)
        np.testing.assert_allclose(exact_res.color_tanimoto[idx], rescored.color_tanimoto[0], atol=1e-4)

    q_excl = ShapeQuery(q_exact).with_exclusions(
        [mols[0].GetConformer(0).GetPositions()[0]], [1.5], weights=[1.0]
    )
    excl_res = overlay(q_excl, db_exact, initial_poses=np.eye(4), clash_weight=0.0, opt_param=1.0)
    assert excl_res.clash_overlap is not None
    assert np.all(np.isfinite(excl_res.clash_overlap))
    for idx in range(len(db_exact)):
        moved = apply_transform(mols[idx], excl_res.transform[idx], conf_id=0)
        rescored = score(q_excl, ShapeSet.from_rdkit([moved], conf_ids=[0], gaussian="exact"))
        np.testing.assert_allclose(excl_res.clash_overlap[idx], rescored.clash_overlap[0], rtol=1e-4)
