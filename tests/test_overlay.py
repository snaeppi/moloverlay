import itertools

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms, rdShapeAlign
from rdkit.Geometry import Point3D

from conftest import embed, shape_only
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
