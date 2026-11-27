import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms, rdShapeAlign

import oracle
from conftest import embed, shape_only
from metalrocs import ShapeSet, overlay, score
from metalrocs._shapeset import BONDI_RADII


def _canonical_alignment(mol, conf_id: int, frame: np.ndarray) -> np.ndarray:
    rd_rot = np.asarray(rdMolTransforms.ComputeCanonicalTransform(mol.GetConformer(conf_id)))[:3, :3]
    return rd_rot @ frame[:3, :3]


def test_element_without_radius_raises():
    with pytest.raises(ValueError):
        ShapeSet.from_rdkit([Chem.MolFromSmiles("C[Hg]C")])


def test_conformers_are_packed_per_molecule(mols):
    shapes = ShapeSet.from_rdkit(mols, conf_ids=[[2, 0]] + [1] * (len(mols) - 1))
    assert len(shapes) == len(mols) + 1
    assert shapes.mol_index[:3].tolist() == [0, 0, 1]
    assert shapes.conf_id[:3].tolist() == [2, 0, 1]
    n_heavy = [m.GetNumHeavyAtoms() for m in mols]
    assert np.diff(shapes.offsets).tolist() == [n_heavy[0]] + n_heavy


def test_matches_rdkit_prepared_shapes(mols):
    shapes = ShapeSet.from_rdkit(mols)
    for k in range(len(shapes)):
        mol = mols[shapes.mol_index[k]]
        cid = int(shapes.conf_id[k])
        prepared = rdShapeAlign.PrepareConformer(mol, cid, shape_only())
        atoms = shapes.atoms[shapes.offsets[k] : shapes.offsets[k + 1]]
        expected_xyz = np.reshape(prepared.coord, (-1, 3))
        np.testing.assert_allclose(atoms[:, :3].mean(axis=0), 0.0, atol=1e-5)
        cov = atoms[:, :3].T @ atoms[:, :3]
        assert np.max(np.abs(cov - np.diag(np.diag(cov)))) < 1e-4
        expected_cov = expected_xyz.T @ expected_xyz
        np.testing.assert_allclose(np.diag(cov), np.diag(expected_cov), atol=1e-3, rtol=1e-5)
        rot = _canonical_alignment(mol, cid, shapes.frame[k])
        assert abs(np.linalg.det(rot) - 1.0) < 1e-5
        np.testing.assert_allclose(atoms[:, :3] @ rot.T, expected_xyz, atol=1e-5)
        np.testing.assert_allclose(atoms[:, 3], prepared.alpha_vector, rtol=1e-6)
        assert shapes.self_overlap[k] == pytest.approx(prepared.sov, rel=1e-5)


def test_features_match_rdkit_prepared_shapes(mols):
    shapes = ShapeSet.from_rdkit(mols)
    xyz_error, color_error = [], []
    for k in range(len(shapes)):
        mol = mols[shapes.mol_index[k]]
        cid = int(shapes.conf_id[k])
        prepared = rdShapeAlign.PrepareConformer(mol, cid)
        n_atoms = shapes.offsets[k + 1] - shapes.offsets[k]
        features = shapes.features[shapes.feature_offsets[k] : shapes.feature_offsets[k + 1]]
        expected = np.reshape(prepared.coord, (-1, 3))[n_atoms:]
        assert features[:, 3].tolist() == list(prepared.atom_type_vector)[n_atoms:]
        rot = _canonical_alignment(mol, cid, shapes.frame[k])
        xyz_error.append(np.abs(features[:, :3] @ rot.T - expected).max())
        color_error.append(abs(shapes.self_color[k] - prepared.sof) / prepared.sof)
    print(
        f"\n{len(shapes)} conformers, {len(shapes.features)} features, feature xyz max |delta| {max(xyz_error):.2e},"
        f" self color max rel error {max(color_error):.2e}"
    )
    assert max(xyz_error) < 1e-5
    assert max(color_error) < 1e-4


def test_features_cover_every_family(mols):
    shapes = ShapeSet.from_rdkit(mols)
    ours = np.bincount(shapes.features[:, 3].astype(int), minlength=6)
    theirs = np.zeros(6, dtype=int)
    for k in range(len(shapes)):
        prepared = rdShapeAlign.PrepareConformer(mols[shapes.mol_index[k]], int(shapes.conf_id[k]))
        theirs += np.bincount(list(prepared.atom_type_vector), minlength=6)
    assert ours[1:].tolist() == theirs[1:].tolist()
    assert all(ours[1:] > 0)


def test_color_false_reads_no_features(mols):
    shapes = ShapeSet.from_rdkit(mols, color=False)
    assert shapes.features.shape == (0, 4)
    assert shapes.feature_offsets.tolist() == [0] * (len(shapes) + 1)
    assert shapes.self_color.tolist() == [0.0] * len(shapes)


def test_frame_maps_back_to_input_coordinates(mols):
    shapes = ShapeSet.from_rdkit(mols)
    for k in range(len(shapes)):
        mol = mols[shapes.mol_index[k]]
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        expected = mol.GetConformer(int(shapes.conf_id[k])).GetPositions()[heavy]
        np.testing.assert_allclose(oracle.input_atoms(shapes, k)[:, :3], expected, atol=1e-4)


def test_degenerate_axes_flags_spheres_and_discs_but_not_rods():
    expected = {
        "ClC(Cl)(Cl)Cl": True,
        "C1CC2CCC1C2": True,
        "c1ccccc1": True,
        "C#CC#C": False,
        "CCCCCCCCCC(=O)O": False,
    }
    for smiles, degenerate in expected.items():
        shapes = ShapeSet.from_rdkit([embed(smiles, 3)], color=False)
        assert shapes.degenerate_axes.tolist() == [degenerate] * 3, smiles


def test_from_arrays_matches_from_rdkit_and_single_conformer_defaults(mols):
    subset = mols[:5]
    ref = ShapeSet.from_rdkit(subset)
    ref_no_color = ShapeSet.from_rdkit(subset, color=False)

    raw_coords, raw_radii, sizes = [], [], []
    for mol in subset:
        heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        idx = [a.GetIdx() for a in heavy]
        radii = np.array([BONDI_RADII[a.GetAtomicNum()] for a in heavy], dtype=np.float64)
        for conf in mol.GetConformers():
            raw_coords.append(conf.GetPositions()[idx])
            raw_radii.append(radii)
            sizes.append(len(idx))

    no_feat = ShapeSet.from_arrays(
        np.concatenate(raw_coords),
        np.concatenate(raw_radii),
        np.concatenate([[0], np.cumsum(sizes)]),
        mol_index=ref_no_color.mol_index,
        conf_id=ref_no_color.conf_id,
    )
    np.testing.assert_allclose(no_feat.atoms, ref_no_color.atoms, atol=1e-6)
    np.testing.assert_array_equal(no_feat.offsets, ref_no_color.offsets)
    np.testing.assert_allclose(no_feat.self_overlap, ref_no_color.self_overlap, rtol=1e-6)
    np.testing.assert_allclose(no_feat.frame, ref_no_color.frame, atol=1e-6)
    assert no_feat.features.shape == (0, 4)

    input_feat_coords = np.concatenate(
        [
            ref.features[a:b, :3].astype(np.float64) @ ref.frame[k, :3, :3].T + ref.frame[k, :3, 3]
            for k, (a, b) in enumerate(zip(ref.feature_offsets[:-1], ref.feature_offsets[1:]))
        ]
    )
    with_feat = ShapeSet.from_arrays(
        np.concatenate(raw_coords),
        np.concatenate(raw_radii),
        np.concatenate([[0], np.cumsum(sizes)]),
        feature_coords=input_feat_coords,
        feature_types=ref.features[:, 3].astype(np.int32),
        feature_offsets=ref.feature_offsets,
        mol_index=ref.mol_index,
        conf_id=ref.conf_id,
    )
    np.testing.assert_allclose(with_feat.atoms, ref.atoms, atol=1e-6)
    np.testing.assert_allclose(with_feat.features[:, :3], ref.features[:, :3], atol=1e-5)
    np.testing.assert_array_equal(with_feat.features[:, 3], ref.features[:, 3])
    np.testing.assert_allclose(with_feat.self_color, ref.self_color, rtol=1e-5)
    np.testing.assert_array_equal(with_feat.degenerate_axes, ref.degenerate_axes)

    single_coords = np.array([[0.0, 0.0, 0.0], [1.5, 0.2, -0.1]], dtype=np.float64)
    single_radii = np.array([1.70, 1.52], dtype=np.float64)
    single_fcoords = np.array([[1.5, 0.2, -0.1]], dtype=np.float64)
    single_ftypes = np.array([2], dtype=np.int32)
    single = ShapeSet.from_arrays(
        single_coords,
        single_radii,
        feature_coords=single_fcoords,
        feature_types=single_ftypes,
    )
    assert len(single) == 1
    assert single.offsets.tolist() == [0, 2]
    assert single.feature_offsets.tolist() == [0, 1]
    assert single.mol_index.tolist() == [0]
    assert single.conf_id.tolist() == [0]
    assert single.self_color[0] > 0.0


def test_from_arrays_rejects_invalid_inputs():
    coords = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]], dtype=np.float64)
    radii = np.array([1.7, 1.7], dtype=np.float64)

    with pytest.raises(ValueError):
        ShapeSet.from_arrays(coords[:0], radii[:0])
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(np.array([[0.0, np.nan, 0.0]]), np.array([1.7]))
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(coords, np.array([1.7, 0.0]))
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(coords, radii, np.array([0, 1, 3]))
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(coords, radii, np.array([0, 2]), mol_index=np.array([0, 1]))
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(coords, radii, np.array([0, 2, 2]))
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(coords, radii, np.array([0, -1, 2]))
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(
            coords,
            radii,
            feature_coords=np.array([[0.0, 0.0, 0.0]]),
            feature_types=np.array([True]),
        )
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(
            coords,
            radii,
            feature_coords=np.array([[0.0, 0.0, 0.0]]),
            feature_types=np.array([0]),
        )
    with pytest.raises(ValueError):
        ShapeSet.from_arrays(
            coords,
            radii,
            np.array([0, 2]),
            feature_coords=np.array([[0.0, 0.0, 0.0]]),
            feature_types=np.array([1]),
        )


def test_save_and_load_round_trip_and_validation(mols, tmp_path):
    for color, suffix in ((True, ".mrocs"), (False, ".npz")):
        src = ShapeSet.from_rdkit(mols[:6], color=color)
        path = tmp_path / f"db{suffix}"
        src.save(path if suffix == ".mrocs" else str(path))
        loaded = ShapeSet.load(path)

        assert len(loaded) == len(src)
        np.testing.assert_array_equal(loaded.atoms, src.atoms)
        np.testing.assert_array_equal(loaded.offsets, src.offsets)
        np.testing.assert_array_equal(loaded.self_overlap, src.self_overlap)
        np.testing.assert_array_equal(loaded.features, src.features)
        np.testing.assert_array_equal(loaded.feature_offsets, src.feature_offsets)
        np.testing.assert_array_equal(loaded.self_color, src.self_color)
        np.testing.assert_array_equal(loaded.frame, src.frame)
        np.testing.assert_array_equal(loaded.mol_index, src.mol_index)
        np.testing.assert_array_equal(loaded.conf_id, src.conf_id)
        np.testing.assert_array_equal(loaded.degenerate_axes, src.degenerate_axes)

        q = ShapeSet.from_rdkit([mols[0]], conf_ids=[0], color=color)
        s_src = score(q, src)
        s_load = score(q, loaded)
        np.testing.assert_array_equal(s_load.shape_tanimoto, s_src.shape_tanimoto)
        np.testing.assert_array_equal(s_load.color_tanimoto, s_src.color_tanimoto)
        o_src = overlay(q, src)
        o_load = overlay(q, loaded)
        np.testing.assert_array_equal(o_load.shape_tanimoto, o_src.shape_tanimoto)
        np.testing.assert_array_equal(o_load.color_tanimoto, o_src.color_tanimoto)

    with pytest.raises(FileNotFoundError):
        ShapeSet.load(tmp_path / "missing.mrocs")

    corrupt = tmp_path / "corrupt.mrocs"
    corrupt.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError):
        ShapeSet.load(corrupt)

    npy_file = tmp_path / "plain.npy"
    np.save(npy_file, np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        ShapeSet.load(npy_file)

    bad_magic = tmp_path / "bad_magic.npz"
    src = ShapeSet.from_rdkit(mols[:2])
    src.save(bad_magic)
    with np.load(bad_magic, allow_pickle=False) as arc:
        payload = {k: arc[k] for k in arc.files}
    payload["format_magic"] = np.frombuffer(b"BADMAGIC", dtype=np.uint8)
    np.savez(bad_magic, **payload)
    with pytest.raises(ValueError):
        ShapeSet.load(bad_magic)

    bad_version = tmp_path / "bad_ver.npz"
    payload["format_magic"] = np.frombuffer(b"MROCS001", dtype=np.uint8)
    payload["format_version"] = np.array([99], dtype=np.uint32)
    np.savez(bad_version, **payload)
    with pytest.raises(ValueError):
        ShapeSet.load(bad_version)

    payload["format_version"] = np.array([1], dtype=np.uint32)
    base_atoms = payload["atoms"].copy()
    for bad_alpha in (-1.0, 1e-20, 1e20):
        bad_atoms = base_atoms.copy()
        bad_atoms[0, 3] = np.float32(bad_alpha)
        payload["atoms"] = bad_atoms
        bad_alpha_path = tmp_path / "bad_alpha.npz"
        np.savez(bad_alpha_path, **payload)
        with pytest.raises(ValueError):
            ShapeSet.load(bad_alpha_path)


def test_from_arrays_snapshots_caller_buffers_and_validates_ranges(tmp_path):
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.4, 0.0]],
        dtype=np.float64,
    )
    radii = np.array([1.7, 1.7, 1.52], dtype=np.float64)
    offsets = np.array([0, 1, 3], dtype=np.uint32)
    feature_coords = np.array([[0.0, 0.0, 0.0], [0.0, 1.4, 0.0]], dtype=np.float64)
    feature_types = np.array([1, 2], dtype=np.int32)
    feature_offsets = np.array([0, 1, 2], dtype=np.uint32)
    mol_index = np.array([0, 1], dtype=np.int32)
    conf_id = np.array([10, 20], dtype=np.int32)

    s = ShapeSet.from_arrays(
        coords,
        radii,
        offsets,
        feature_coords=feature_coords,
        feature_types=feature_types,
        feature_offsets=feature_offsets,
        mol_index=mol_index,
        conf_id=conf_id,
    )

    offsets[1] = 2
    feature_offsets[1] = 2
    mol_index[0] = 99
    conf_id[1] = 99
    assert s.offsets.tolist() == [0, 1, 3]
    assert s.feature_offsets.tolist() == [0, 1, 2]
    assert s.mol_index.tolist() == [0, 1]
    assert s.conf_id.tolist() == [10, 20]

    with pytest.raises(ValueError):
        s.offsets[1] = 2

    archive_path = tmp_path / "snap.mrocs"
    s.save(archive_path)
    reloaded = ShapeSet.load(archive_path)
    assert reloaded.offsets.tolist() == [0, 1, 3]

    for bad_radius in (1e-20, 1e20):
        with pytest.raises(ValueError):
            ShapeSet.from_arrays(np.array([[0.0, 0.0, 0.0]]), np.array([bad_radius]))

    with pytest.raises(ValueError):
        ShapeSet.from_arrays(np.array([[1e39, 0.0, 0.0]]), np.array([1.7]))

    tiny = ShapeSet.from_arrays(
        np.array([[0.0, 0.0, 0.0], [1.5e-155, 0.0, 0.0]], dtype=np.float64),
        np.array([1.7, 1.7], dtype=np.float64),
    )
    assert np.isfinite(tiny.frame).all()
    assert np.isfinite(tiny.self_overlap).all() and tiny.self_overlap[0] > 0.0
    tiny_path = tmp_path / "tiny.mrocs"
    tiny.save(tiny_path)
    assert ShapeSet.load(tiny_path).self_overlap.tolist() == tiny.self_overlap.tolist()
