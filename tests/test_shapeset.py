import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdShapeAlign

import oracle
from conftest import embed, shape_only
from metalrocs import ShapeSet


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
        prepared = rdShapeAlign.PrepareConformer(mol, int(shapes.conf_id[k]), shape_only())
        atoms = shapes.atoms[shapes.offsets[k] : shapes.offsets[k + 1]]
        np.testing.assert_allclose(atoms[:, :3], np.reshape(prepared.coord, (-1, 3)), atol=1e-5)
        np.testing.assert_allclose(atoms[:, 3], prepared.alpha_vector, rtol=1e-6)
        assert shapes.self_overlap[k] == pytest.approx(prepared.sov, rel=1e-5)


def test_features_match_rdkit_prepared_shapes(mols):
    shapes = ShapeSet.from_rdkit(mols)
    xyz_error, color_error = [], []
    for k in range(len(shapes)):
        mol = mols[shapes.mol_index[k]]
        prepared = rdShapeAlign.PrepareConformer(mol, int(shapes.conf_id[k]))
        n_atoms = shapes.offsets[k + 1] - shapes.offsets[k]
        features = shapes.features[shapes.feature_offsets[k] : shapes.feature_offsets[k + 1]]
        expected = np.reshape(prepared.coord, (-1, 3))[n_atoms:]
        assert features[:, 3].tolist() == list(prepared.atom_type_vector)[n_atoms:]
        xyz_error.append(np.abs(features[:, :3] - expected).max())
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
