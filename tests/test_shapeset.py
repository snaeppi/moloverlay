import gzip
import struct
import warnings
from mmap import mmap

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms, rdShapeAlign

import oracle
from conftest import embed, shape_only
from metalrocs import ShapeSet, overlay, score, write_aligned_sdf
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


@pytest.mark.parametrize("color", [False, True])
def test_aligned_archive_and_read_only_mapping(mols, tmp_path, color):
    src = ShapeSet.from_rdkit(mols[:2], color=color)
    path = tmp_path / "db.mrocs"
    src.save(path)
    data = path.read_bytes()
    assert len(data) % 16384 == 0
    assert struct.unpack_from("<8sII", data) == (b"MROCSBIN", 1, 10)
    sections = list(struct.iter_unpack("<IIQQ", data[16 : 16 + 10 * 24]))
    assert all(offset % 16384 == 0 for _, _, offset, _ in sections)
    _, _, atoms_offset, atoms_size = sections[0]
    assert data[atoms_offset : atoms_offset + atoms_size] == src.atoms.tobytes()

    mapped = ShapeSet.load(path, mmap=True)
    src[0].save(path)
    assert len(ShapeSet.load(path)) == 1
    for name in ("atoms", "features", "offsets", "frame", "mol_index", "conf_id"):
        array = getattr(mapped, name)
        assert isinstance(array.base, mmap)
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, getattr(src, name))
    np.testing.assert_array_equal(overlay(src[0], mapped).combo, overlay(src[0], src).combo)


@pytest.mark.parametrize(
    ("offset", "fmt", "value", "error"),
    [
        pytest.param(8, "<I", 99, "unsupported ShapeSet format version", id="version"),
        pytest.param(12, "<I", 2**32 - 1, "exceeds header page", id="section-count"),
        pytest.param(24, "<Q", 16385, "invalid ShapeSet section directory", id="unaligned-offset"),
        pytest.param(32, "<Q", 2**64 - 1, "invalid ShapeSet section directory", id="payload-bounds"),
        pytest.param(40, "<I", 1, "invalid ShapeSet section directory", id="duplicate-id"),
        pytest.param(48, "<Q", 16384, "invalid ShapeSet section directory", id="overlapping-payload"),
        pytest.param(16, "<I", 999, "unknown required ShapeSet section 999", id="unknown-required-id"),
    ],
)
def test_aligned_archive_rejects_invalid_directory(mols, tmp_path, offset, fmt, value, error):
    path = tmp_path / "db.mrocs"
    ShapeSet.from_rdkit(mols[:1]).save(path)
    data = bytearray(path.read_bytes())
    struct.pack_into(fmt, data, offset, value)
    path.write_bytes(data)
    with pytest.raises(ValueError, match=error):
        ShapeSet.load(path, mmap=True)


def test_aligned_archive_rejects_invalid_payload(mols, tmp_path):
    src = ShapeSet.from_rdkit(mols[:1])
    path = tmp_path / "db.mrocs"
    src.save(path)
    data = path.read_bytes()
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="file size must be a multiple"):
        ShapeSet.load(path)

    broken = bytearray(data)
    _, _, flags_offset, _ = struct.unpack_from("<IIQQ", data, 16 + 9 * 24)
    broken[flags_offset] = 2
    path.write_bytes(broken)
    with pytest.raises(ValueError, match="invalid boolean bytes"):
        ShapeSet.load(path)

    _, _, features_offset, _ = struct.unpack_from("<IIQQ", data, 16 + 3 * 24)
    for invalid_type in (0.0, 1.5, 32.0):
        broken = bytearray(data)
        struct.pack_into("<f", broken, features_offset + 12, invalid_type)
        path.write_bytes(broken)
        with pytest.raises(ValueError, match="feature type"):
            ShapeSet.load(path, mmap=True)


def test_loads_pre_alignment_archive_by_signature(mols, tmp_path):
    src = ShapeSet.from_rdkit(mols[:1])
    arrays = {
        "atoms": src.atoms,
        "offsets": src.offsets,
        "self_overlap": src.self_overlap,
        "features": src.features,
        "feature_offsets": src.feature_offsets,
        "self_color": src.self_color,
        "frame": src.frame,
        "mol_index": src.mol_index,
        "conf_id": src.conf_id,
        "degenerate_axes": src.degenerate_axes,
    }
    path = tmp_path / "legacy.mrocs"
    with path.open("wb") as f:
        np.savez(
            f, format_magic=np.frombuffer(b"MROCS001", dtype=np.uint8),
            format_version=np.array([1], dtype=np.uint32), **arrays,
        )
    loaded = ShapeSet.load(path)
    for name, values in arrays.items():
        np.testing.assert_array_equal(getattr(loaded, name), values)
    with pytest.raises(ValueError, match="mmap requires"):
        ShapeSet.load(path, mmap=True)


def test_molecule_names_follow_molecule_indices(mols, tmp_path):
    first, last = (Chem.Mol(mol) for mol in mols[:2])
    first.SetProp("_Name", "ZINC0001")
    last.SetProp("_Name", "ChEMBL β")
    src = ShapeSet.from_rdkit([first, None, last], workers=2, skip_invalid=True)
    assert src.molecule_names == {0: "ZINC0001", 2: "ChEMBL β"}
    with pytest.raises(TypeError):
        src.molecule_names[0] = "changed"

    subset = src[[len(src) - 1, 0, len(src) - 1]]
    assert subset.molecule_names == src.molecule_names
    assert src[-1].molecule_names == {2: "ChEMBL β"}
    combined = ShapeSet.concat([src[-1], src[0], src[-1]])
    assert combined.mol_index.tolist() == [2, 3, 4]
    assert combined.molecule_names == {2: "ChEMBL β", 3: "ZINC0001", 4: "ChEMBL β"}
    assert ShapeSet.concat([src, subset], reindex_molecules=False).molecule_names == src.molecule_names
    conflicting = ShapeSet.from_rdkit([last])
    with pytest.raises(ValueError, match="conflicting names"):
        ShapeSet.concat([src, conflicting], reindex_molecules=False)

    for suffix in (".mrocs", ".npz"):
        path = tmp_path / f"named{suffix}"
        combined.save(path)
        restored = ShapeSet.load(path, mmap=suffix == ".mrocs")
        assert restored.molecule_names == combined.molecule_names
        np.testing.assert_array_equal(restored.mol_index, combined.mol_index)

    path = tmp_path / "named.mrocs"
    data = bytearray(path.read_bytes())
    struct.pack_into("<I", data, 16 + 10 * 24, 0x80000002)
    path.write_bytes(data)
    assert ShapeSet.load(path).molecule_names == {}

    path = tmp_path / "named.sdf"
    with Chem.SDWriter(str(path)) as writer:
        writer.write(first)
        writer.write(last)
    assert ShapeSet.from_sdf(path).molecule_names == {0: "ZINC0001", 1: "ChEMBL β"}
    batches = list(ShapeSet.iter_sdf(path, batch_size=1, workers=2))
    assert [batch.molecule_names for batch in batches] == [{0: "ZINC0001"}, {1: "ChEMBL β"}]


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
    names = {np.int32(1): "CHEMBL10"}

    s = ShapeSet.from_arrays(
        coords,
        radii,
        offsets,
        feature_coords=feature_coords,
        feature_types=feature_types,
        feature_offsets=feature_offsets,
        mol_index=mol_index,
        conf_id=conf_id,
        molecule_names=names,
    )

    offsets[1] = 2
    feature_offsets[1] = 2
    mol_index[0] = 99
    conf_id[1] = 99
    names.clear()
    assert s.offsets.tolist() == [0, 1, 3]
    assert s.feature_offsets.tolist() == [0, 1, 2]
    assert s.mol_index.tolist() == [0, 1]
    assert s.conf_id.tolist() == [10, 20]
    assert s.molecule_names == {1: "CHEMBL10"}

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


def test_shapeset_indexing_slicing_and_concat(mols):
    full = ShapeSet.from_rdkit(mols[:5])
    q = ShapeSet.from_rdkit([mols[0]], conf_ids=[0])
    full_scores = score(q, full)

    single = full[-1]
    assert len(single) == 1
    assert single.mol_index.tolist() == [int(full.mol_index[-1])]
    assert single.conf_id.tolist() == [int(full.conf_id[-1])]

    cont = full[2:7]
    assert len(cont) == 5
    np.testing.assert_array_equal(cont.self_overlap, full.self_overlap[2:7])
    np.testing.assert_array_equal(score(q, cont).shape_tanimoto, full_scores.shape_tanimoto[2:7])

    strided = full[1:12:3]
    idx = np.array([1, 4, 7, 10])
    np.testing.assert_array_equal(strided.self_overlap, full.self_overlap[idx])
    np.testing.assert_array_equal(strided.mol_index, full.mol_index[idx])
    np.testing.assert_array_equal(
        score(q, strided).shape_tanimoto, full_scores.shape_tanimoto[idx]
    )

    reordered = full[[4, -1, 0, 4]]
    expected_idx = [4, len(full) - 1, 0, 4]
    np.testing.assert_array_equal(reordered.self_overlap, full.self_overlap[expected_idx])
    np.testing.assert_array_equal(reordered.conf_id, full.conf_id[expected_idx])

    mask = full.mol_index % 2 == 0
    masked = full[mask]
    np.testing.assert_array_equal(masked.mol_index, full.mol_index[mask])
    np.testing.assert_array_equal(
        overlay(q, masked).shape_tanimoto, overlay(q, full).shape_tanimoto[mask]
    )

    joined = ShapeSet.concat([full[:6], full[6:]], reindex_molecules=False)
    assert len(joined) == len(full)
    np.testing.assert_array_equal(joined.atoms, full.atoms)
    np.testing.assert_array_equal(joined.offsets, full.offsets)
    np.testing.assert_array_equal(joined.mol_index, full.mol_index)

    reindexed = ShapeSet.concat([full[:3], full[:3]], reindex_molecules=True)
    assert reindexed.mol_index.tolist() == [0, 0, 0, 1, 1, 1]

    with pytest.raises(IndexError):
        _ = full[len(full)]
    with pytest.raises(IndexError):
        _ = full[np.array([True, False])]
    with pytest.raises(TypeError):
        _ = full[True]
    with pytest.raises(ValueError):
        _ = full[3:3]
    with pytest.raises(ValueError):
        _ = full[np.zeros(len(full), dtype=bool)]
    with pytest.raises(ValueError):
        ShapeSet.concat([])


def test_from_rdkit_parallel_and_iter_rdkit(mols):
    seq = ShapeSet.from_rdkit(mols, workers=1)
    par = ShapeSet.from_rdkit(mols, workers=2)
    np.testing.assert_allclose(par.atoms, seq.atoms, atol=1e-6)
    np.testing.assert_allclose(par.features, seq.features, atol=1e-6)
    np.testing.assert_array_equal(par.mol_index, seq.mol_index)
    np.testing.assert_array_equal(par.conf_id, seq.conf_id)

    for workers in (1, 2):
        batches = list(ShapeSet.iter_rdkit(mols, batch_size=7, workers=workers))
        assert len(batches) > 1
        assert all(len(b) <= 7 for b in batches)
        joined = ShapeSet.concat(batches, reindex_molecules=False)
        np.testing.assert_allclose(joined.atoms, seq.atoms, atol=1e-6)
        np.testing.assert_array_equal(joined.mol_index, seq.mol_index)
        np.testing.assert_array_equal(joined.conf_id, seq.conf_id)

    many_confs = [embed("CCCCO", 5), embed("c1ccccc1", 2)]
    big_batches = list(ShapeSet.iter_rdkit(many_confs, batch_size=3))
    assert [len(b) for b in big_batches] == [5, 2]
    assert ShapeSet.concat(big_batches, reindex_molecules=False).mol_index.tolist() == [
        0, 0, 0, 0, 0, 1, 1
    ]


def test_from_sdf_and_iter_sdf(mols, tmp_path):
    sdf_path = tmp_path / "mols.sdf"
    gz_path = tmp_path / "mols.sdf.gz"
    subset = mols[:6]
    writer = Chem.SDWriter(str(sdf_path))
    for mol in subset:
        writer.write(mol, confId=0)
    writer.close()
    gz_path.write_bytes(gzip.compress(sdf_path.read_bytes()))

    ref = ShapeSet.from_rdkit(subset, conf_ids=[0] * len(subset))
    sdf_ref = ShapeSet.from_rdkit(Chem.SDMolSupplier(str(sdf_path), removeHs=False))
    for path in (sdf_path, gz_path):
        for workers in (1, 2):
            loaded = ShapeSet.from_sdf(path, workers=workers)
            np.testing.assert_allclose(loaded.atoms, sdf_ref.atoms, atol=1e-6)
            np.testing.assert_allclose(loaded.atoms, ref.atoms, atol=5e-4)
            np.testing.assert_allclose(loaded.self_overlap, sdf_ref.self_overlap, rtol=1e-6)
            np.testing.assert_array_equal(loaded.mol_index, sdf_ref.mol_index)

            streamed = list(ShapeSet.iter_sdf(path, batch_size=2, workers=workers))
            assert [len(b) for b in streamed] == [2, 2, 2]
            joined = ShapeSet.concat(streamed, reindex_molecules=False)
            np.testing.assert_allclose(joined.atoms, loaded.atoms, atol=1e-6)
            np.testing.assert_array_equal(joined.mol_index, loaded.mol_index)

    mol_2d = Chem.MolFromSmiles("CCO")
    AllChem.Compute2DCoords(mol_2d)
    mol_hg = Chem.AddHs(Chem.MolFromSmiles("C[Hg]C"))
    AllChem.EmbedMolecule(mol_hg, randomSeed=1)
    bad_sdf = tmp_path / "mixed.sdf"
    w_mixed = Chem.SDWriter(str(bad_sdf))
    w_mixed.write(subset[0], confId=0)
    w_mixed.write(mol_2d, confId=0)
    w_mixed.write(mol_hg, confId=0)
    w_mixed.write(subset[1], confId=0)
    w_mixed.close()
    bad_sdf.write_text(bad_sdf.read_text() + "CORRUPT_BLOCK\n$$$$\n")

    with pytest.raises(ValueError):
        ShapeSet.from_sdf(bad_sdf, skip_invalid=False)
    for workers in (1, 2):
        clean = ShapeSet.from_sdf(bad_sdf, skip_invalid=True, workers=workers)
        assert clean.mol_index.tolist() == [0, 3]
        assert len(clean) == 2

    empty_sdf = tmp_path / "empty.sdf"
    empty_sdf.write_text("")
    with pytest.raises(ValueError):
        ShapeSet.from_sdf(empty_sdf)


def test_group_by_sdf_and_streaming(tmp_path):
    mol_a = embed("CC(=O)O", 3, seed=1)
    mol_b = embed("CCO", 2, seed=2)
    sdf_path = tmp_path / "grouped.sdf"
    gz_path = tmp_path / "grouped.sdf.gz"

    records = [
        (mol_a, 0, "molA", "ID_A"),
        (mol_a, 1, "molA", "ID_A"),
        (mol_a, 2, "molA", "ID_A"),
        (mol_b, 0, "molB", "ID_B"),
        (mol_b, 1, "molB", "ID_B"),
    ]
    with Chem.SDWriter(str(sdf_path)) as writer:
        for mol, cid, name, mol_id in records:
            copy = Chem.Mol(mol, confId=cid)
            copy.SetProp("_Name", name)
            copy.SetProp("mol_id", mol_id)
            writer.write(copy, confId=cid)
    gz_path.write_bytes(gzip.compress(sdf_path.read_bytes()))

    for path in (sdf_path, gz_path):
        for group_by in ("_Name", "mol_id"):
            for workers in (1, 2):
                loaded = ShapeSet.from_sdf(path, group_by=group_by, workers=workers)
                assert loaded.mol_index.tolist() == [0, 0, 0, 3, 3]
                assert loaded.conf_id.tolist() == [0, 1, 2, 0, 1]
                assert loaded.molecule_names == {0: "molA", 3: "molB"}

                batches = list(ShapeSet.iter_sdf(path, batch_size=2, group_by=group_by, workers=workers))
                assert [len(b) for b in batches] == [3, 2]
                assert batches[0].mol_index.tolist() == [0, 0, 0]
                assert batches[1].mol_index.tolist() == [3, 3]
                joined = ShapeSet.concat(batches, reindex_molecules=False)
                np.testing.assert_array_equal(joined.mol_index, loaded.mol_index)
                np.testing.assert_array_equal(joined.conf_id, loaded.conf_id)

    noncontig_path = tmp_path / "noncontig.sdf"
    with Chem.SDWriter(str(noncontig_path)) as writer:
        for mol, cid, name, mol_id in [
            (mol_a, 0, "molA", "ID_A"),
            (mol_b, 0, "molB", "ID_B"),
            (mol_a, 1, "molA", "ID_A"),
        ]:
            copy = Chem.Mol(mol, confId=cid)
            copy.SetProp("_Name", name)
            copy.SetProp("mol_id", mol_id)
            writer.write(copy, confId=cid)
    noncontig = ShapeSet.from_sdf(noncontig_path, group_by="mol_id")
    assert noncontig.mol_index.tolist() == [0, 1, 0]
    assert noncontig.conf_id.tolist() == [0, 0, 1]
    assert noncontig._record_index is not None
    assert noncontig._record_index.tolist() == [0, 1, 2]

    for workers in (1, 2):
        with pytest.raises(ValueError, match="nonconsecutive"):
            list(ShapeSet.iter_sdf(noncontig_path, batch_size=10, group_by="mol_id", workers=workers))

    tag_ws_path = tmp_path / "whitespace_tags.sdf"
    with Chem.SDWriter(str(tag_ws_path)) as writer:
        for mol, cid, mol_id in ((mol_a, 0, "tag"), (mol_b, 0, "tag "), (mol_a, 1, "first\nsecond")):
            copy = Chem.Mol(mol, confId=cid)
            copy.SetProp("_Name", "")
            copy.SetProp("mol_id", mol_id)
            writer.write(copy, confId=cid)
    ws_loaded = ShapeSet.from_sdf(tag_ws_path, group_by="mol_id")
    assert ws_loaded.mol_index.tolist() == [0, 1, 2]
    assert ws_loaded.molecule_names == {0: "tag", 1: "tag", 2: "first"}

    many_path = tmp_path / "many_grouped.sdf"
    with Chem.SDWriter(str(many_path)) as writer:
        for idx in range(262):
            rec = Chem.Mol(mol_b, confId=0)
            name = "boundary" if 254 <= idx <= 258 else f"mol_{idx}"
            rec.SetProp("_Name", name)
            writer.write(rec, confId=0)
    many_batches = list(ShapeSet.iter_sdf(many_path, batch_size=260, group_by="_Name", workers=2))
    boundary_batches = [b for b in many_batches if 254 in b.mol_index]
    assert len(boundary_batches) == 1
    assert boundary_batches[0].conf_id[boundary_batches[0].mol_index == 254].tolist() == [0, 1, 2, 3, 4]

    missing_prop = tmp_path / "missing_prop.sdf"
    with Chem.SDWriter(str(missing_prop)) as writer:
        c0 = Chem.Mol(mol_a, confId=0)
        c0.SetProp("mol_id", "ID_A")
        writer.write(c0, confId=0)
        writer.write(Chem.Mol(mol_b, confId=0), confId=0)
        c1 = Chem.Mol(mol_a, confId=1)
        c1.SetProp("mol_id", "ID_A")
        writer.write(c1, confId=1)
    with pytest.raises(ValueError, match="missing group_by"):
        ShapeSet.from_sdf(missing_prop, group_by="mol_id")
    skipped = ShapeSet.from_sdf(missing_prop, group_by="mol_id", skip_invalid=True)
    assert skipped.mol_index.tolist() == [0, 0]
    assert skipped.conf_id.tolist() == [0, 1]
    assert skipped._record_index is not None and skipped._record_index.tolist() == [0, 2]
    assert skipped.molecule_names == {0: "ID_A"}

    [stream_skipped] = list(ShapeSet.iter_sdf(missing_prop, batch_size=10, group_by="mol_id", skip_invalid=True))
    assert stream_skipped.mol_index.tolist() == [0, 0]
    assert stream_skipped.conf_id.tolist() == [0, 1]

    dup_concat = ShapeSet.concat([noncontig, noncontig[1]])
    assert dup_concat._record_index is not None and dup_concat._record_index.tolist() == [0, 1, 2, 1]
    dup_src = list(Chem.SDMolSupplier(str(noncontig_path), removeHs=False))
    dup_scores = overlay(noncontig[:1], dup_concat)
    dup_sdf = tmp_path / "dup_concat.sdf"
    write_aligned_sdf(dup_sdf, dup_src, dup_concat, dup_scores, indices=[3])
    [dup_mol] = list(Chem.SDMolSupplier(str(dup_sdf), removeHs=False))
    assert dup_mol.GetProp("_Name") == "molB"
    assert dup_mol.GetIntProp("conf_id") == 0

    dup_nonzero = ShapeSet.concat([noncontig, noncontig[2]])
    assert dup_nonzero._record_index is not None and dup_nonzero._record_index.tolist() == [0, 1, 2, 2]
    dup_nz_scores = overlay(noncontig[:1], dup_nonzero)
    dup_nz_sdf = tmp_path / "dup_nz.sdf"
    write_aligned_sdf(dup_nz_sdf, dup_src, dup_nonzero, dup_nz_scores, indices=[3])
    [dup_nz_mol] = list(Chem.SDMolSupplier(str(dup_nz_sdf), removeHs=False))
    assert dup_nz_mol.GetProp("_Name") == "molA"
    assert dup_nz_mol.GetIntProp("conf_id") == 1

    ungrouped_same = ShapeSet.from_sdf(noncontig_path)
    mixed_same = ShapeSet.concat([noncontig, ungrouped_same[0]])
    assert mixed_same._record_index is not None and mixed_same._record_index.tolist() == [0, 1, 2, 0]
    mixed_scores = overlay(noncontig[:1], mixed_same)
    mixed_sdf = tmp_path / "mixed_same.sdf"
    write_aligned_sdf(mixed_sdf, dup_src, mixed_same, mixed_scores, indices=[2, 3])
    mixed_out = list(Chem.SDMolSupplier(str(mixed_sdf), removeHs=False))
    assert [m.GetProp("_Name") for m in mixed_out] == ["molA", "molA"]
    assert [m.GetIntProp("conf_id") for m in mixed_out] == [1, 0]

    eth_mol = embed("CCO", 2)
    eth_mol.SetProp("_Name", "ethanol")
    am_mol = embed("CCN", 1)
    am_mol.SetProp("_Name", "ethylamine")
    eth_sdf = tmp_path / "ethanol.sdf"
    am_sdf = tmp_path / "ethylamine.sdf"
    with Chem.SDWriter(str(eth_sdf)) as writer:
        for cid in (0, 1):
            writer.write(eth_mol, confId=cid)
    with Chem.SDWriter(str(am_sdf)) as writer:
        writer.write(am_mol, confId=0)

    eth_db = ShapeSet.from_sdf(eth_sdf, group_by="_Name")
    am_db = ShapeSet.from_sdf(am_sdf, group_by="_Name")
    sep_concat = ShapeSet.concat([eth_db, am_db])
    assert sep_concat._record_index is not None and sep_concat._record_index.tolist() == [-1, -1, -1]
    sep_scores = overlay(eth_db[:1], sep_concat)
    sep_out = tmp_path / "sep_concat.sdf"
    eth_recs = list(Chem.SDMolSupplier(str(eth_sdf), removeHs=False))
    am_recs = list(Chem.SDMolSupplier(str(am_sdf), removeHs=False))
    with pytest.raises(ValueError, match="concatenated grouped sources"):
        write_aligned_sdf(sep_out, eth_recs + am_recs, sep_concat, sep_scores)

    joined_arc = tmp_path / "joined_ambiguous.mrocs"
    sep_concat.save(joined_arc)
    joined_reloaded = ShapeSet.load(joined_arc)
    assert joined_reloaded._record_index is not None and joined_reloaded._record_index.tolist() == [-1, -1, -1]
    with pytest.raises(ValueError, match="concatenated grouped sources"):
        write_aligned_sdf(sep_out, eth_recs + am_recs, joined_reloaded, sep_scores)

    am_three_sdf = tmp_path / "ethylamine_three.sdf"
    with Chem.SDWriter(str(am_three_sdf)) as writer:
        for rec_mol, rec_name in ((eth_recs[0], "pad0"), (eth_recs[1], "pad1"), (am_mol, "ethylamine")):
            cp = Chem.Mol(rec_mol)
            cp.SetProp("_Name", rec_name)
            writer.write(cp, confId=0)
    eth_arc = tmp_path / "ethanol.mrocs"
    am_arc = tmp_path / "ethylamine_slice2.mrocs"
    eth_db.save(eth_arc)
    ShapeSet.from_sdf(am_three_sdf, group_by="_Name")[2].save(am_arc)
    disk_sep = ShapeSet.concat([ShapeSet.load(eth_arc), ShapeSet.load(am_arc)])
    assert disk_sep._record_index is not None and disk_sep._record_index.tolist() == [-1, -1, -1]
    with pytest.raises(ValueError, match="concatenated grouped sources"):
        write_aligned_sdf(sep_out, eth_recs + [am_mol], disk_sep, overlay(eth_db[:1], disk_sep))

    nc_arc = tmp_path / "noncontig.mrocs"
    noncontig.save(nc_arc)
    nc_loaded = ShapeSet.load(nc_arc)
    assert ShapeSet.concat([nc_loaded, nc_loaded[2]])._record_index.tolist() == [0, 1, 2, 2]

    shard0_arc = tmp_path / "shard0.mrocs"
    shard1_arc = tmp_path / "shard1.mrocs"
    noncontig[:1].save(shard0_arc)
    noncontig[1:].save(shard1_arc)
    disjoint_shards = ShapeSet.concat([ShapeSet.load(shard0_arc), ShapeSet.load(shard1_arc)], reindex_molecules=False)
    assert disjoint_shards._record_index is not None and disjoint_shards._record_index.tolist() == [0, 1, 2]
    assert ShapeSet.concat([disjoint_shards, disjoint_shards[2]])._record_index.tolist() == [0, 1, 2, 2]
    disjoint_sdf = tmp_path / "disjoint_shards.sdf"
    write_aligned_sdf(disjoint_sdf, dup_src, disjoint_shards, overlay(noncontig[:1], disjoint_shards), indices=[2])
    [disjoint_hit] = list(Chem.SDMolSupplier(str(disjoint_sdf), removeHs=False))
    assert disjoint_hit.GetProp("_Name") == "molA" and disjoint_hit.GetIntProp("conf_id") == 1


def test_grouped_archive_compatibility_and_source_identity(tmp_path, monkeypatch):
    eth = embed("CCO", 2)
    eth.SetProp("_Name", "ethanol")
    am = embed("CCN", 1)
    am.SetProp("_Name", "ethylamine")
    sdf_path = tmp_path / "lib.sdf"
    with Chem.SDWriter(str(sdf_path)) as writer:
        writer.write(eth, confId=0)
        writer.write(am, confId=0)
        writer.write(eth, confId=1)

    grouped = ShapeSet.from_sdf(sdf_path, group_by="_Name")
    flat = ShapeSet.from_sdf(sdf_path)
    src_mols = list(Chem.SDMolSupplier(str(sdf_path), removeHs=False))

    from dataclasses import replace as _dc_replace

    neg_idx_db = _dc_replace(flat[:1], mol_index=np.array([-1], dtype=np.int32), molecule_names={})
    with pytest.raises(ValueError, match="missing molecule for mol_index -1"):
        write_aligned_sdf(tmp_path / "neg_list.sdf", src_mols, neg_idx_db, score(flat[:1], neg_idx_db))
    write_aligned_sdf(tmp_path / "neg_map.sdf", {-1: src_mols[0]}, neg_idx_db, score(flat[:1], neg_idx_db))

    from metalrocs._shapeset_io import _HEADER, _SECTION, _SKIPPABLE

    grouped_mrocs = tmp_path / "grouped.mrocs"
    grouped_npz = tmp_path / "grouped.npz"
    flat_mrocs = tmp_path / "flat.mrocs"
    flat_npz = tmp_path / "flat.npz"
    grouped.save(grouped_mrocs)
    grouped.save(grouped_npz)
    flat.save(flat_mrocs)
    flat.save(flat_npz)

    with grouped_mrocs.open("rb") as f:
        _, _, g_count = _HEADER.unpack(f.read(_HEADER.size))
        g_kinds = [_SECTION.unpack(f.read(_SECTION.size))[0] for _ in range(g_count)]
    assert 18 in g_kinds
    assert (_SKIPPABLE | 0x13) in g_kinds
    with flat_mrocs.open("rb") as f:
        _, _, f_count = _HEADER.unpack(f.read(_HEADER.size))
        f_kinds = [_SECTION.unpack(f.read(_SECTION.size))[0] for _ in range(f_count)]
    assert 18 not in f_kinds
    assert (_SKIPPABLE | 0x13) in f_kinds
    with np.load(grouped_npz, allow_pickle=False) as z:
        assert int(z["format_version"][0]) == 3
    with np.load(flat_npz, allow_pickle=False) as z:
        assert int(z["format_version"][0]) in (1, 2)

    mixed_reloaded = ShapeSet.concat([ShapeSet.load(grouped_mrocs), ShapeSet.load(flat_mrocs)[1]])
    assert mixed_reloaded._record_index is not None and mixed_reloaded._record_index.tolist() == [0, 1, 2, 1]
    write_aligned_sdf(
        tmp_path / "mixed_reloaded.sdf",
        src_mols,
        mixed_reloaded,
        overlay(flat[:1], mixed_reloaded),
        indices=[2, 3],
    )
    mixed_npz = ShapeSet.concat([ShapeSet.load(grouped_npz), ShapeSet.load(flat_npz)[1]])
    assert mixed_npz._record_index is not None and mixed_npz._record_index.tolist() == [0, 1, 2, 1]

    import metalrocs._rdkit_io as rdkit_io

    repl_sdf = tmp_path / "replacement.sdf"
    with Chem.SDWriter(str(repl_sdf)) as writer:
        writer.write(am, confId=0)
    swap_target = tmp_path / "swapped.sdf"
    with Chem.SDWriter(str(swap_target)) as writer:
        writer.write(eth, confId=0)

    orig_token_fn = rdkit_io._sdf_source_token_file

    def token_then_replace(fh):
        tok = orig_token_fn(fh)
        import os

        if fh.name == str(swap_target) and repl_sdf.exists():
            os.replace(repl_sdf, swap_target)
        return tok

    monkeypatch.setattr(rdkit_io, "_sdf_source_token_file", token_then_replace)
    old_loaded = ShapeSet.from_sdf(swap_target, group_by="_Name")
    new_loaded = ShapeSet.from_sdf(swap_target, group_by="_Name")
    swapped_concat = ShapeSet.concat([old_loaded, new_loaded])
    assert swapped_concat._record_index is not None and swapped_concat._record_index.tolist() == [-1, -1]
    with pytest.raises(ValueError, match="concatenated grouped sources"):
        write_aligned_sdf(tmp_path / "swapped_err.sdf", [src_mols[0], am], swapped_concat, score(flat[:1], swapped_concat))

    stripped_v3 = tmp_path / "stripped_v3.npz"
    with np.load(grouped_npz, allow_pickle=False) as z:
        stripped_fields = {k: z[k] for k in z.files if k != "record_index"}
    np.savez(stripped_v3, **stripped_fields)
    with pytest.raises(ValueError, match="record_index"):
        ShapeSet.load(stripped_v3, mmap=False)


def test_parallel_and_skip_invalid_edge_cases(mols):
    far = Chem.Mol(mols[0])
    conf = far.GetConformer(0)
    pos = conf.GetPositions() + np.array([1e8, 0.0, 0.0])
    for idx, p in enumerate(pos):
        conf.SetAtomPosition(idx, tuple(float(v) for v in p))
    seq = ShapeSet.from_rdkit([far], workers=1)
    par = ShapeSet.from_rdkit([far], workers=2)
    np.testing.assert_allclose(par.atoms, seq.atoms, atol=1e-6)
    np.testing.assert_allclose(par.self_overlap, seq.self_overlap, rtol=1e-6)

    multi = embed("CCO", 2)
    with pytest.raises(ValueError):
        ShapeSet.from_rdkit([multi], conf_ids=[[77, 0]], skip_invalid=False)
    for workers in (1, 2):
        kept = ShapeSet.from_rdkit([multi], conf_ids=[[77, 0]], skip_invalid=True, workers=workers)
        assert kept.conf_id.tolist() == [0]

    nan_mol = embed("CCO", 2)
    nan_mol.GetConformer(0).SetAtomPosition(0, (float("nan"), 0.0, 0.0))
    with pytest.raises(ValueError):
        ShapeSet.from_rdkit([nan_mol], skip_invalid=False)
    for workers in (1, 2):
        kept = ShapeSet.from_rdkit([nan_mol], skip_invalid=True, workers=workers)
        assert kept.conf_id.tolist() == [1]

    with pytest.raises(IndexError):
        _ = seq[np.array([np.iinfo(np.uint64).max], dtype=np.uint64)]

    i32 = np.iinfo(np.int32)
    base_coords = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float64)
    s1 = ShapeSet.from_arrays(
        base_coords,
        np.array([1.7, 1.7]),
        offsets=np.array([0, 1, 2], dtype=np.uint32),
        mol_index=np.array([i32.max, i32.min], dtype=np.int32),
    )
    s2 = ShapeSet.from_arrays(
        base_coords[:1],
        np.array([1.7]),
        mol_index=np.array([i32.max], dtype=np.int32),
    )
    with pytest.raises(ValueError):
        ShapeSet.concat([s1, s2], reindex_molecules=True)

    for workers in (1, 2):
        with pytest.raises(OverflowError):
            ShapeSet.from_rdkit(
                [multi], conf_ids=[[2**31, 0]], skip_invalid=False, workers=workers
            )
        kept = ShapeSet.from_rdkit(
            [multi], conf_ids=[[2**31, 0]], skip_invalid=True, workers=workers
        )
        assert kept.conf_id.tolist() == [0]

    extreme_mol = embed("CCO", 2)
    c0 = extreme_mol.GetConformer(0)
    c0.SetAtomPosition(0, (-3e38, 0.0, 0.0))
    c0.SetAtomPosition(1, (3e38, 0.0, 0.0))
    c0.SetAtomPosition(2, (3e38, 0.0, 0.0))
    for workers in (1, 2):
        with pytest.raises(ValueError):
            ShapeSet.from_rdkit([extreme_mol], skip_invalid=False, workers=workers)
        kept = ShapeSet.from_rdkit([extreme_mol], skip_invalid=True, workers=workers)
        assert kept.conf_id.tolist() == [1]

    inf_mol = embed("CCO", 2)
    inf_mol.GetConformer(0).SetAtomPosition(0, (float("inf"), 0.0, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for workers in (1, 2):
            with pytest.raises(ValueError):
                ShapeSet.from_rdkit([inf_mol], skip_invalid=False, workers=workers)
            kept = ShapeSet.from_rdkit([inf_mol], skip_invalid=True, workers=workers)
            assert kept.conf_id.tolist() == [1]
