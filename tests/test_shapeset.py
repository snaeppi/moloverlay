import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdShapeAlign

import oracle
from metalrocs import ShapeSet


def shape_options():
    options = rdShapeAlign.ShapeInputOptions()
    options.useColors = False
    return options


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
        prepared = rdShapeAlign.PrepareConformer(mol, int(shapes.conf_id[k]), shape_options())
        atoms = shapes.atoms[shapes.offsets[k] : shapes.offsets[k + 1]]
        np.testing.assert_allclose(atoms[:, :3], np.reshape(prepared.coord, (-1, 3)), atol=1e-5)
        np.testing.assert_allclose(atoms[:, 3], prepared.alpha_vector, rtol=1e-6)
        assert shapes.self_overlap[k] == pytest.approx(prepared.sov, rel=1e-5)


def test_frame_maps_back_to_input_coordinates(mols):
    shapes = ShapeSet.from_rdkit(mols)
    for k in range(len(shapes)):
        mol = mols[shapes.mol_index[k]]
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        expected = mol.GetConformer(int(shapes.conf_id[k])).GetPositions()[heavy]
        np.testing.assert_allclose(oracle.input_atoms(shapes, k)[:, :3], expected, atol=1e-4)


def test_degenerate_axes_flags_spheres_and_discs_but_not_rods():
    from conftest import embed

    # A sphere and a disc each have two near-equal principal second moments, so
    # pubchem-align3d gives them 16 start poses instead of 4. A rod gets 4.
    expected = {
        "ClC(Cl)(Cl)Cl": True,
        "C1CC2CCC1C2": True,
        "c1ccccc1": True,
        "C#CC#C": False,
        "CCCCCCCCCC(=O)O": False,
    }
    for smiles, degenerate in expected.items():
        shapes = ShapeSet.from_rdkit([embed(smiles, 3)])
        assert shapes.degenerate_axes.tolist() == [degenerate] * 3, smiles
