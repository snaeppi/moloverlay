import itertools

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms, rdShapeAlign
from rdkit.Geometry import Point3D

from conftest import embed, shape_only
from metalrocs import ShapeSet, apply_transform, overlay, overlay_batch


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
