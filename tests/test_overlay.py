"""The unit 4 gates: self overlay, transform consistency, and search quality against RDKit."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms, rdShapeAlign

from conftest import shape_only
from metalrocs import ShapeSet, overlay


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


def test_transform_reproduces_the_reported_score(mols):
    database = ShapeSet.from_rdkit(mols)
    for i in range(0, len(mols), 5):
        result = overlay(ShapeSet.from_rdkit([mols[i]], conf_ids=[0]), database)
        for k in range(len(database)):
            moved = Chem.Mol(mols[database.mol_index[k]])
            conf = moved.GetConformer(int(database.conf_id[k]))
            rdMolTransforms.TransformConformer(conf, result.transform[k].astype(np.float64))
            rescored, _ = rdShapeAlign.ScoreMol(mols[i], moved, shape_only(), shape_only(), 0, conf.GetId())
            assert abs(rescored - result.shape_tanimoto[k]) < 1e-3


def test_search_is_at_least_as_good_as_rdkit(mols):
    database = ShapeSet.from_rdkit(mols)
    ours, theirs = [], []
    for i in range(0, len(mols), 3):
        ours.extend(overlay(ShapeSet.from_rdkit([mols[i]], conf_ids=[0]), database).shape_tanimoto)
        reference = rdShapeAlign.PrepareConformer(mols[i], 0, shape_only())
        for k in range(len(database)):
            probe = rdShapeAlign.PrepareConformer(mols[database.mol_index[k]], int(database.conf_id[k]), shape_only())
            theirs.append(rdShapeAlign.AlignShapes(reference, probe)[0])
    delta = np.array(ours) - np.array(theirs)
    # The port follows RDKit's step rules, so it lands on RDKit's optimum for nearly every
    # pair. It runs every start to the end, so where it differs it should be higher.
    matched = np.mean(np.abs(delta) < 1e-4)
    not_worse = np.mean(delta >= -1e-3)
    print(
        f"\n{len(delta)} pairs, ours - RDKit: min {delta.min():+.5f}, median {np.median(delta):+.5f},"
        f" max {delta.max():+.4f}; {matched:.1%} within 1e-4, {not_worse:.1%} at least RDKit - 1e-3"
    )
    assert len(delta) >= 200
    assert matched >= 0.98
    assert not_worse >= 0.99
