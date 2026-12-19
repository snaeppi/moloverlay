import math
from decimal import Decimal

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

from moloverlay import ShapeQuery, ShapeSet, overlay, overlay_shards, score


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

    shard_path = tmp_path / "db.shapes"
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
    query_bool_off = ShapeQuery(plain).add_feature(query_coords.mean(axis=0), 1, weight=True).with_feature_weight(0, False)
    assert query_bool_off.shape.feature_weights.tolist() == [0.0]
    fit = ShapeSet.from_arrays(fit_coords, radii, feature_coords=[fit_coords.mean(axis=0)], feature_types=[1])
    expected = overlay(plain, fit, opt_param=0.0)
    actual = overlay(query, fit, opt_param=0.0)
    np.testing.assert_allclose(actual.shape_tanimoto, expected.shape_tanimoto, atol=1e-6)
    np.testing.assert_allclose(actual.transform, expected.transform, atol=1e-6)


def test_with_receptor_filters_by_cutoff_handles_metals_and_validates(tmp_path):
    ligand = ShapeSet.from_arrays([[0.0, 0.0, 0.0]], [1.5])
    base = ShapeQuery(ligand)

    receptor = Chem.RWMol()
    c_near = receptor.AddAtom(Chem.Atom(6))
    zn_near = receptor.AddAtom(Chem.Atom(30))
    o_far = receptor.AddAtom(Chem.Atom(8))
    h_near = receptor.AddAtom(Chem.Atom(1))
    conf = Chem.Conformer(4)
    conf.SetAtomPosition(c_near, Point3D(0.6, 0.0, 0.0))
    conf.SetAtomPosition(zn_near, Point3D(0.0, 2.5, 0.0))
    conf.SetAtomPosition(o_far, Point3D(8.0, 0.0, 0.0))
    conf.SetAtomPosition(h_near, Point3D(0.3, 0.0, 0.0))
    conf.Set3D(True)
    receptor.AddConformer(conf, assignId=True)
    rec_mol = receptor.GetMol()

    pocket = base.with_receptor(rec_mol, cutoff=3.0, weight=1.4)
    assert pocket.exclusions is not None
    assert len(pocket.exclusions) == 2
    np.testing.assert_allclose(pocket.exclusions[:, :3], [[0.6, 0.0, 0.0], [0.0, 2.5, 0.0]])
    expected_zn_r = Chem.GetPeriodicTable().GetRvdw(30)
    np.testing.assert_allclose(pocket.exclusions[:, 3], [1.70, expected_zn_r])
    np.testing.assert_allclose(pocket.exclusions[:, 4], [1.4, 1.4])

    manual = base.with_exclusions(
        [[0.6, 0.0, 0.0], [0.0, 2.5, 0.0]],
        [1.70, expected_zn_r],
        weights=[1.4, 1.4],
    )
    np.testing.assert_allclose(score(pocket, ligand).clash_overlap, score(manual, ligand).clash_overlap)

    all_heavy = base.with_receptor(rec_mol, cutoff=None, weight=0.5)
    assert all_heavy.exclusions is not None and len(all_heavy.exclusions) == 3

    empty_pocket = base.with_receptor(rec_mol, cutoff=0.5)
    assert empty_pocket.exclusions is None
    assert score(empty_pocket, ligand).clash_overlap is None

    for bad_kwargs in (
        {"cutoff": 0.0},
        {"cutoff": -1.0},
        {"cutoff": True},
        {"cutoff": float("nan")},
        {"weight": -0.1},
        {"weight": True},
    ):
        with pytest.raises(ValueError):
            base.with_receptor(rec_mol, **bad_kwargs)

    conf_2d = Chem.Conformer(conf)
    conf_2d.Set3D(False)
    mol_2d = Chem.Mol(rec_mol)
    mol_2d.RemoveAllConformers()
    mol_2d.AddConformer(conf_2d, assignId=True)
    with pytest.raises(ValueError):
        base.with_receptor(mol_2d)

    from moloverlay._rdkit_io import extract_receptor_exclusions

    tiny_mol = Chem.RWMol()
    tiny_atom = tiny_mol.AddAtom(Chem.Atom(6))
    tiny_conf = Chem.Conformer(1)
    tiny_conf.SetAtomPosition(tiny_atom, Point3D(8e-201, 8e-201, 8e-201))
    tiny_conf.Set3D(True)
    tiny_mol.AddConformer(tiny_conf, assignId=True)
    assert base.with_receptor(tiny_mol.GetMol(), cutoff=1e-200).exclusions is None

    huge_mol = Chem.RWMol()
    huge_near = huge_mol.AddAtom(Chem.Atom(6))
    huge_far = huge_mol.AddAtom(Chem.Atom(6))
    huge_diag_out = huge_mol.AddAtom(Chem.Atom(6))
    huge_diag_in = huge_mol.AddAtom(Chem.Atom(6))
    huge_conf = Chem.Conformer(4)
    huge_conf.SetAtomPosition(huge_near, Point3D(1e200, 0.0, 0.0))
    huge_conf.SetAtomPosition(huge_far, Point3D(2e200, 0.0, 0.0))
    huge_conf.SetAtomPosition(huge_diag_out, Point3D(1.3e308, 1.3e308, 0.0))
    huge_conf.SetAtomPosition(huge_diag_in, Point3D(1.0e308, 1.0e308, 0.0))
    huge_conf.Set3D(True)
    huge_mol.AddConformer(huge_conf, assignId=True)
    with np.errstate(over="raise"):
        huge_coords, _ = extract_receptor_exclusions(
            huge_mol.GetMol(), np.array([[0.0, 0.0, 0.0]]), cutoff=1e200
        )
        assert len(huge_coords) == 1
        diag_coords, _ = extract_receptor_exclusions(
            huge_mol.GetMol(), np.array([[0.0, 0.0, 0.0]]), cutoff=1.7e308
        )
        assert len(diag_coords) == 3
    tiny_dist_coords, _ = extract_receptor_exclusions(
        huge_mol.GetMol(), np.array([[0.0, 0.0, 0.0]]), cutoff=1e-308
    )
    assert len(tiny_dist_coords) == 0
    with pytest.raises(ValueError, match="query coordinates"):
        extract_receptor_exclusions(huge_mol.GetMol(), np.array([[float("nan"), 0.0, 0.0]]), cutoff=1.0)

    boundary_ligand = ShapeSet.from_arrays([[8.0, 0.0, 0.0]], [1.5])
    boundary_rec = Chem.RWMol()
    at_cutoff = boundary_rec.AddAtom(Chem.Atom(6))
    past_cutoff = boundary_rec.AddAtom(Chem.Atom(6))
    b_conf = Chem.Conformer(2)
    b_conf.SetAtomPosition(at_cutoff, Point3D(14.0, 0.0, 0.0))
    b_conf.SetAtomPosition(past_cutoff, Point3D(14.0000001, 0.0, 0.0))
    b_conf.Set3D(True)
    boundary_rec.AddConformer(b_conf, assignId=True)
    boundary_query = ShapeQuery(boundary_ligand).with_receptor(boundary_rec.GetMol(), cutoff=6.0)
    assert boundary_query.exclusions is not None
    np.testing.assert_allclose(boundary_query.exclusions[:, :3], [[14.0, 0.0, 0.0]], rtol=0.0, atol=0.0)

    boundary_loaded_rec = Chem.RWMol()
    bl_in = boundary_loaded_rec.AddAtom(Chem.Atom(6))
    bl_out = boundary_loaded_rec.AddAtom(Chem.Atom(6))
    bl_conf = Chem.Conformer(2)
    bl_conf.SetAtomPosition(bl_in, Point3D(14.0, 0.0, 0.0))
    bl_conf.SetAtomPosition(bl_out, Point3D(14.000001, 0.0, 0.0))
    bl_conf.Set3D(True)
    boundary_loaded_rec.AddConformer(bl_conf, assignId=True)
    boundary_path = tmp_path / "boundary.shapes"
    boundary_ligand.save(boundary_path)
    boundary_loaded_query = ShapeQuery(ShapeSet.load(boundary_path)).with_receptor(
        boundary_loaded_rec.GetMol(), cutoff=6.0
    )
    assert boundary_loaded_query.exclusions is not None
    np.testing.assert_allclose(boundary_loaded_query.exclusions[:, :3], [[14.0, 0.0, 0.0]], rtol=0.0, atol=0.0)

    far_x = float(2**27)
    far_ligand = ShapeSet.from_arrays([[far_x, 0.0, 0.0]], [1.5])
    far_rec = Chem.RWMol()
    f_in = far_rec.AddAtom(Chem.Atom(6))
    f_out = far_rec.AddAtom(Chem.Atom(6))
    f_conf = Chem.Conformer(2)
    f_conf.SetAtomPosition(f_in, Point3D(far_x + 6.0, 0.0, 0.0))
    f_conf.SetAtomPosition(f_out, Point3D(far_x + 8.0, 0.0, 0.0))
    f_conf.Set3D(True)
    far_rec.AddConformer(f_conf, assignId=True)
    far_query = ShapeQuery(far_ligand).with_receptor(far_rec.GetMol(), cutoff=6.0)
    assert far_query.exclusions is not None
    np.testing.assert_allclose(far_query.exclusions[:, :3], [[far_x + 6.0, 0.0, 0.0]], rtol=0.0, atol=0.0)

    far_loaded_rec = Chem.RWMol()
    fl_in = far_loaded_rec.AddAtom(Chem.Atom(6))
    fl_out = far_loaded_rec.AddAtom(Chem.Atom(6))
    fl_conf = Chem.Conformer(2)
    fl_conf.SetAtomPosition(fl_in, Point3D(far_x + 6.0, 0.0, 0.0))
    fl_conf.SetAtomPosition(fl_out, Point3D(far_x + 16.0, 0.0, 0.0))
    fl_conf.Set3D(True)
    far_loaded_rec.AddConformer(fl_conf, assignId=True)
    far_path = tmp_path / "far.shapes"
    far_ligand.save(far_path)
    far_loaded_query = ShapeQuery(ShapeSet.load(far_path)).with_receptor(far_loaded_rec.GetMol(), cutoff=6.0)
    assert far_loaded_query.exclusions is not None
    np.testing.assert_allclose(far_loaded_query.exclusions[:, :3], [[far_x + 6.0, 0.0, 0.0]], rtol=0.0, atol=0.0)

    diag_origin = ShapeSet.from_arrays([[0.0, 0.0, 0.0]], [1.5])
    diag_rec = Chem.RWMol()
    diag_in = diag_rec.AddAtom(Chem.Atom(6))
    diag_out = diag_rec.AddAtom(Chem.Atom(6))
    d_conf = Chem.Conformer(2)
    d_conf.SetAtomPosition(diag_in, Point3D(4.0, 4.0, 2.0))
    d_conf.SetAtomPosition(diag_out, Point3D(4.0, 4.0, 2.0001))
    d_conf.Set3D(True)
    diag_rec.AddConformer(d_conf, assignId=True)
    diag_query = ShapeQuery(diag_origin).with_receptor(diag_rec.GetMol(), cutoff=6.0)
    assert diag_query.exclusions is not None
    np.testing.assert_allclose(diag_query.exclusions[:, :3], [[4.0, 4.0, 2.0]])

    for bad_weight in (Decimal("-1e-400"), 10**400):
        with pytest.raises(ValueError):
            ShapeQuery(boundary_ligand).add_feature([8.0, 0.0, 0.0], 1, weight=bad_weight)
        with pytest.raises(ValueError):
            ShapeQuery(boundary_ligand).with_receptor(boundary_rec.GetMol(), weight=bad_weight)
    valid_dec = ShapeQuery(boundary_ligand).add_feature([8.0, 0.0, 0.0], 1, weight=Decimal("1.5"))
    assert valid_dec.shape.feature_weights.tolist() == [1.5]
    with pytest.raises(ValueError):
        valid_dec.with_feature_weight(0, Decimal("-1e-400"))

    s = (1.0 + 2.0**-26) / 4.0
    ulp_rec = Chem.RWMol()
    ulp_in = ulp_rec.AddAtom(Chem.Atom(6))
    ulp_out = ulp_rec.AddAtom(Chem.Atom(6))
    ulp_conf = Chem.Conformer(2)
    ulp_conf.SetAtomPosition(ulp_in, Point3D(12.0 * s, 9.0 * s, 20.0 * s))
    ulp_conf.SetAtomPosition(ulp_out, Point3D(12.0 * s, 9.0 * s, math.nextafter(20.0 * s, math.inf)))
    ulp_conf.Set3D(True)
    ulp_rec.AddConformer(ulp_conf, assignId=True)
    ulp_query = ShapeQuery(diag_origin).with_receptor(ulp_rec.GetMol(), cutoff=25.0 * s)
    assert ulp_query.exclusions is not None
    np.testing.assert_allclose(ulp_query.exclusions[:, :3], [[12.0 * s, 9.0 * s, 20.0 * s]], rtol=0.0, atol=0.0)

    sub_coords, _ = extract_receptor_exclusions(
        huge_mol.GetMol(), np.array([[0.0, 0.0, 0.0]]), cutoff=math.nextafter(0.0, math.inf)
    )
    assert len(sub_coords) == 0

    tri_coords = np.array([[2.0, 3.0, -4.0], [3.0, 0.0, 0.0], [1.0, -2.0, 4.0]])
    tri_ligand = ShapeSet.from_arrays(tri_coords, [1.7, 1.7, 1.7])
    tri_rec_tight = Chem.RWMol()
    tri_in_tight = tri_rec_tight.AddAtom(Chem.Atom(6))
    tri_out_tight = tri_rec_tight.AddAtom(Chem.Atom(6))
    tt_conf = Chem.Conformer(2)
    tt_conf.SetAtomPosition(tri_in_tight, Point3D(9.0, 0.0, 0.0))
    tt_conf.SetAtomPosition(tri_out_tight, Point3D(9.0000001, 0.0, 0.0))
    tt_conf.Set3D(True)
    tri_rec_tight.AddConformer(tt_conf, assignId=True)
    tri_query_mem = ShapeQuery(tri_ligand).with_receptor(tri_rec_tight.GetMol())
    assert tri_query_mem.exclusions is not None
    np.testing.assert_allclose(tri_query_mem.exclusions[:, :3], [[9.0, 0.0, 0.0]], rtol=0.0, atol=0.0)

    tri_rec = Chem.RWMol()
    tri_in = tri_rec.AddAtom(Chem.Atom(6))
    tri_out = tri_rec.AddAtom(Chem.Atom(6))
    t_conf = Chem.Conformer(2)
    t_conf.SetAtomPosition(tri_in, Point3D(9.0, 0.0, 0.0))
    t_conf.SetAtomPosition(tri_out, Point3D(9.0001, 0.0, 0.0))
    t_conf.Set3D(True)
    tri_rec.AddConformer(t_conf, assignId=True)
    tri_path = tmp_path / "tri.shapes"
    tri_ligand.save(tri_path)
    tri_query = ShapeQuery(ShapeSet.load(tri_path)).with_receptor(tri_rec.GetMol())
    assert tri_query.exclusions is not None
    np.testing.assert_allclose(tri_query.exclusions[:, :3], [[9.0, 0.0, 0.0]], rtol=0.0, atol=0.0)

    shifted_coords = tri_coords + np.array([100.1, -200.3, 300.7])
    shifted_ligand = ShapeSet.from_arrays(shifted_coords, [1.7, 1.7, 1.7])
    shifted_rec = Chem.RWMol()
    s_in = shifted_rec.AddAtom(Chem.Atom(6))
    s_out = shifted_rec.AddAtom(Chem.Atom(6))
    s_conf = Chem.Conformer(2)
    s_conf.SetAtomPosition(s_in, Point3D(float(shifted_coords[1, 0] + 6.0), float(shifted_coords[1, 1]), float(shifted_coords[1, 2])))
    s_conf.SetAtomPosition(s_out, Point3D(float(shifted_coords[1, 0] + 6.0000001), float(shifted_coords[1, 1]), float(shifted_coords[1, 2])))
    s_conf.Set3D(True)
    shifted_rec.AddConformer(s_conf, assignId=True)
    shifted_query = ShapeQuery(shifted_ligand).with_receptor(shifted_rec.GetMol())
    assert shifted_query.exclusions is not None
    np.testing.assert_allclose(shifted_query.exclusions[:, :3], [shifted_coords[1] + np.array([6.0, 0.0, 0.0])], rtol=0.0, atol=0.0)

    boundary_pts = np.array([
        shifted_coords[i] + sign * 6.0 * np.eye(3)[axis]
        for i in range(3)
        for axis in range(3)
        for sign in (-1.0, 1.0)
    ])
    shifted_all_rec = Chem.RWMol()
    all_pts = np.vstack([boundary_pts, [shifted_coords[1] + np.array([6.0001, 0.0, 0.0])]])
    all_conf = Chem.Conformer(len(all_pts))
    for atom_idx, pt in enumerate(all_pts):
        aid = shifted_all_rec.AddAtom(Chem.Atom(6))
        all_conf.SetAtomPosition(aid, Point3D(float(pt[0]), float(pt[1]), float(pt[2])))
    all_conf.Set3D(True)
    shifted_all_rec.AddConformer(all_conf, assignId=True)

    shifted_path = tmp_path / "shifted.shapes"
    shifted_sq = tmp_path / "shifted.sq"
    shifted_ligand.save(shifted_path)
    ShapeQuery(shifted_ligand).save(shifted_sq)
    two_conf = ShapeSet.from_arrays(np.vstack([shifted_coords, shifted_coords]), [1.7] * 6, offsets=[0, 3, 6])
    for target_query in (
        ShapeQuery(shifted_ligand),
        ShapeQuery(ShapeSet.load(shifted_path)),
        ShapeQuery.load(shifted_sq),
        ShapeQuery(two_conf[0]),
    ):
        checked = target_query.with_receptor(shifted_all_rec.GetMol())
        assert checked.exclusions is not None
        np.testing.assert_allclose(checked.exclusions[:, :3], boundary_pts, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("gaussian", ["pubchem", "exact"])
@pytest.mark.parametrize("n_exclusions", [1, 2, 7, 65])
def test_exclusion_lane_splitting_and_specialization_match_oracle(gaussian, n_exclusions):
    from moloverlay import ColorForceField
    from moloverlay._color import KAPPA, P

    rng = np.random.default_rng(314 + n_exclusions)
    q_coords = rng.normal(scale=1.5, size=(12, 3))
    q_radii = rng.uniform(1.4, 1.8, size=12)
    f_coords = q_coords[:10] + rng.normal(scale=0.15, size=(10, 3))
    f_radii = q_radii[:10]
    excl_coords = q_coords[0] + rng.normal(scale=1.2, size=(n_exclusions, 3))
    excl_radii = rng.uniform(1.3, 1.8, size=n_exclusions)
    excl_weights = rng.uniform(0.3, 1.5, size=n_exclusions)

    ff = ColorForceField.mills_dean()
    q_feat_coords = q_coords[:4]
    f_feat_coords = f_coords[:4]
    feat_types = [1, 2, 3, 6]

    q_shape = ShapeSet.from_arrays(
        q_coords, q_radii, atom_weights=rng.uniform(0.5, 1.5, size=12),
        feature_coords=q_feat_coords, feature_types=feat_types,
        feature_weights=[1.0, 0.8, 1.2, 0.5], force_field=ff, gaussian=gaussian,
    )
    f_shape = ShapeSet.from_arrays(
        f_coords, f_radii, atom_weights=rng.uniform(0.5, 1.5, size=10),
        feature_coords=f_feat_coords, feature_types=feat_types,
        force_field=ff, gaussian=gaussian,
    )
    query = ShapeQuery(q_shape).with_exclusions(excl_coords, excl_radii, weights=excl_weights)

    def pair_overlap_f64(a_xyz, a_r, a_w, b_xyz, b_r, b_w):
        aa = KAPPA / np.square(a_r)[:, None]
        ab = KAPPA / np.square(b_r)[None, :]
        d2 = np.square(a_xyz[:, None, :] - b_xyz[None, :, :]).sum(axis=-1)
        s = aa + ab
        g = aa * ab / s
        if gaussian == "exact":
            e = np.exp(-g * d2)
        else:
            e = np.where(d2 < 4.5**2, (1.0 - g * d2 / 1024.0) ** 1024, 0.0)
        return float((a_w[:, None] * b_w[None, :] * (P**2) * (np.pi / s) ** 1.5 * e).sum())

    fixed = score(query, f_shape)
    expected_clash = pair_overlap_f64(
        f_coords, f_radii, f_shape.atom_weights.astype(np.float64),
        excl_coords, excl_radii, excl_weights,
    )
    expected_ov = pair_overlap_f64(
        f_coords, f_radii, f_shape.atom_weights.astype(np.float64),
        q_coords, q_radii, q_shape.atom_weights.astype(np.float64),
    )
    np.testing.assert_allclose(fixed.clash_overlap[0], expected_clash, rtol=2e-5)
    np.testing.assert_allclose(fixed.overlap[0], expected_ov, rtol=2e-5)

    res = overlay(query, f_shape, starts="current", opt_param=0.5, clash_weight=0.75)
    tf = res.transform[0].astype(np.float64)
    moved_f = f_coords @ tf[:3, :3].T + tf[:3, 3]
    moved_clash = pair_overlap_f64(
        moved_f, f_radii, f_shape.atom_weights.astype(np.float64),
        excl_coords, excl_radii, excl_weights,
    )
    moved_ov = pair_overlap_f64(
        moved_f, f_radii, f_shape.atom_weights.astype(np.float64),
        q_coords, q_radii, q_shape.atom_weights.astype(np.float64),
    )
    np.testing.assert_allclose(res.clash_overlap[0], moved_clash, rtol=2e-5)
    np.testing.assert_allclose(res.overlap[0], moved_ov, rtol=2e-5)
    assert (moved_ov - 0.75 * moved_clash) >= (expected_ov - 0.75 * expected_clash) - 1e-3
