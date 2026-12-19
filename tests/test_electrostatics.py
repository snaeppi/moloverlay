import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from conftest import embed
from moloverlay import ShapeSet, electrostatic_score, electrostatic_score_rdkit, overlay


def _esp_oracle(query, query_charges, fit, fit_charges):
    amplitude = np.array([
        [15.90600036, 3.9534831, 17.61453176],
        [3.9534831, 5.21580206, 1.91045387],
        [17.61453176, 1.91045387, 238.75820253],
    ])
    decay = np.array([
        [0.02495, 0.04539319, 0.00247124],
        [0.04539319, 0.2513, 0.00258662],
        [0.00247124, 0.00258662, 0.0013],
    ])

    def integral(xyz_a, q_a, xyz_b, q_b):
        distances_sq = np.square(xyz_a[:, None] - xyz_b).sum(axis=-1)
        kernel = (amplitude * np.exp(-distances_sq[..., None, None] * decay)).sum(axis=(-2, -1))
        return q_a @ kernel @ q_b

    aa = integral(query, query_charges, query, query_charges)
    bb = integral(fit, fit_charges, fit, fit_charges)
    ab = integral(query, query_charges, fit, fit_charges)
    return ab / (aa + bb - ab)


def test_fixed_pose_electrostatics_matches_gaussian_integrals():
    query = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 1]], dtype=float)
    query_charges = np.array([0.5, -0.3, -0.2])
    fit = np.array([[0.1, 0, 0], [1, 1.4, 0]], dtype=float)
    fit_charges = np.array([-0.7, 0.7])
    translation = np.array([0.4, -0.25, 0.1])
    transforms = np.stack([np.eye(4), np.eye(4)])
    transforms[1, :3, 3] = translation
    result = electrostatic_score(
        query, query_charges, np.concatenate([query, fit]), np.concatenate([query_charges, fit_charges]),
        fit_offsets=[0, 3, 5], transform=transforms,
    )
    expected = [1, _esp_oracle(query, query_charges, fit + translation, fit_charges)]
    np.testing.assert_allclose(result, expected, atol=2e-6)


def test_signed_and_zero_charge_scores():
    xyz = [[0, 0, 0], [1, 0, 0]]
    q = [0.4, -0.4]
    np.testing.assert_allclose(electrostatic_score(xyz, q, xyz, [-0.4, 0.4]), -1 / 3, atol=1e-6)
    np.testing.assert_array_equal(electrostatic_score(xyz, q, xyz, [0, 0]), [0.0])
    np.testing.assert_array_equal(electrostatic_score(xyz, [0, 0], xyz, [0, 0]), [0.0])
    with pytest.raises(ValueError):
        electrostatic_score(xyz, q, xyz, [0])


def test_nearly_canceling_fields_keep_their_similarity():
    query = np.array([[0, 0, 0], [0.001, 0, 0]])
    fit = query + [0.002, 0, 0]
    charges = np.array([1.0, -1.0])
    expected = _esp_oracle(query, charges, fit, charges)
    np.testing.assert_allclose(electrostatic_score(query, charges, fit, charges), expected, atol=2e-6)


def test_electrostatic_score_rdkit_charges_add_hs_transforms_and_validation():
    acid_h = embed("CC(=O)O", 2, seed=11)
    amide_h = embed("CC(=O)N", 2, seed=17)
    acid_no_h = Chem.RemoveHs(acid_h)
    amide_no_h = Chem.RemoveHs(amide_h)

    n_acid_before = acid_no_h.GetNumAtoms()
    n_amide_before = amide_no_h.GetNumAtoms()
    scores = electrostatic_score_rdkit(acid_no_h, [acid_no_h, amide_no_h], fit_conf_ids=[0, [0, 1]])
    assert acid_no_h.GetNumAtoms() == n_acid_before
    assert amide_no_h.GetNumAtoms() == n_amide_before
    assert not any(a.HasProp("_GasteigerCharge") for a in acid_no_h.GetAtoms())
    assert scores.shape == (3,)
    assert scores[0] == pytest.approx(1.0, abs=1e-6)

    q_work = Chem.AddHs(Chem.Mol(acid_no_h, confId=0), addCoords=True)
    AllChem.ComputeGasteigerCharges(q_work)
    q_charges = [float(a.GetProp("_GasteigerCharge")) for a in q_work.GetAtoms()]
    f_work = Chem.AddHs(Chem.Mol(amide_no_h), addCoords=True)
    AllChem.ComputeGasteigerCharges(f_work)
    f_charges = [float(a.GetProp("_GasteigerCharge")) for a in f_work.GetAtoms()]
    manual = electrostatic_score(
        q_work.GetConformer().GetPositions(),
        q_charges,
        f_work.GetConformer(1).GetPositions(),
        f_charges,
    )
    np.testing.assert_allclose(scores[2], manual[0], atol=1e-6)

    mmff_scores = electrostatic_score_rdkit(acid_h, amide_h, charges="mmff")
    q_mmff = AllChem.MMFFGetMoleculeProperties(acid_h)
    f_mmff = AllChem.MMFFGetMoleculeProperties(amide_h)
    q_mmff_charges = [q_mmff.GetMMFFPartialCharge(i) for i in range(acid_h.GetNumAtoms())]
    f_mmff_charges = [f_mmff.GetMMFFPartialCharge(i) for i in range(amide_h.GetNumAtoms())]
    expected_mmff = electrostatic_score(
        acid_h.GetConformer().GetPositions(),
        q_mmff_charges,
        np.concatenate([amide_h.GetConformer(0).GetPositions(), amide_h.GetConformer(1).GetPositions()]),
        f_mmff_charges + f_mmff_charges,
        fit_offsets=[0, amide_h.GetNumAtoms(), 2 * amide_h.GetNumAtoms()],
    )
    np.testing.assert_allclose(mmff_scores, expected_mmff, atol=1e-6)

    for idx, atom in enumerate(acid_h.GetAtoms()):
        atom.SetDoubleProp("custom_q", (-1.0) ** idx * 0.1)
    for idx, atom in enumerate(amide_h.GetAtoms()):
        atom.SetDoubleProp("custom_q", (-1.0) ** idx * 0.2)
    aligned = overlay(ShapeSet.from_rdkit([acid_h], conf_ids=[0]), ShapeSet.from_rdkit([amide_h], conf_ids=[0]))
    prop_scores = electrostatic_score_rdkit(
        acid_h, amide_h, query_conf_id=0, fit_conf_ids=0, charge_prop="custom_q", transform=aligned.transform,
    )
    manual_prop = electrostatic_score(
        acid_h.GetConformer(0).GetPositions(),
        [float(a.GetProp("custom_q")) for a in acid_h.GetAtoms()],
        amide_h.GetConformer(0).GetPositions(),
        [float(a.GetProp("custom_q")) for a in amide_h.GetAtoms()],
        transform=aligned.transform,
    )
    np.testing.assert_allclose(prop_scores, manual_prop, atol=1e-6)

    with pytest.raises(ValueError, match="charges"):
        electrostatic_score_rdkit(acid_h, amide_h, **{"charges": "am1bcc"})
    with pytest.raises(ValueError, match="add_hs"):
        electrostatic_score_rdkit(acid_h, amide_h, charge_prop="custom_q", add_hs=True)
    with pytest.raises(ValueError, match="missing charge property"):
        electrostatic_score_rdkit(acid_h, amide_h, charge_prop="missing_q")

    nh4 = Chem.MolFromSmiles("[NH4+]")
    AllChem.EmbedMolecule(nh4, randomSeed=5)
    nh4_h = Chem.AddHs(nh4, addCoords=True)
    assert electrostatic_score_rdkit(nh4, nh4_h)[0] == pytest.approx(1.0, abs=1e-6)

    bool_mol = Chem.Mol(acid_h)
    for atom in bool_mol.GetAtoms():
        atom.SetBoolProp("bool_q", True)
    with pytest.raises(ValueError, match="invalid charge property"):
        electrostatic_score_rdkit(bool_mol, amide_h, charge_prop="bool_q", add_hs=False)

    cu_atom = Chem.MolFromSmiles("[Cu+2]")
    cu_conf = Chem.Conformer(1)
    cu_conf.SetAtomPosition(0, (3.0, 0.0, 0.0))
    cu_conf.Set3D(True)
    cu_atom.AddConformer(cu_conf, assignId=True)
    cu_mol = Chem.CombineMols(Chem.AddHs(embed("CCO", 1), addCoords=True), cu_atom)
    with pytest.raises(ValueError, match="Gasteiger"):
        electrostatic_score_rdkit(acid_h, cu_mol, add_hs=False)
    for idx, atom in enumerate(cu_mol.GetAtoms()):
        atom.SetDoubleProp("custom_q", 2.0 if atom.GetAtomicNum() == 29 else (-0.1 if idx % 2 else 0.1))
    cu_scores = electrostatic_score_rdkit(acid_h, cu_mol, charge_prop="custom_q")
    assert np.isfinite(cu_scores).all()


def test_gpu_electrostatic_transforms_cover_shared_per_fit_large_origin_and_affine():
    rng = np.random.default_rng(42)
    query = np.array([[0.0, 0.0, 0.0], [1.5, 0.2, -0.3], [-0.4, 1.8, 0.6], [0.2, -0.5, 2.1]])
    q_chg = np.array([0.45, -0.35, -0.25, 0.15])
    fit_a = np.array([[0.2, -0.1, 0.3], [1.3, 0.7, -0.2], [-0.5, 1.4, 0.8]])
    chg_a = np.array([-0.5, 0.3, 0.2])
    fit_b = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.6, 0.4], [0.3, 0.2, 1.5]])
    chg_b = np.array([0.6, -0.2, -0.3, -0.1])

    rot_a, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot_a *= np.sign(np.linalg.det(rot_a))
    rot_b, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot_b *= np.sign(np.linalg.det(rot_b))

    tf_shared = np.eye(4)
    tf_shared[:3, :3] = rot_a
    tf_shared[:3, 3] = [0.6, -0.4, 0.2]

    fits = np.concatenate([fit_a, fit_b])
    fit_charges = np.concatenate([chg_a, chg_b])
    offsets = np.array([0, len(fit_a), len(fits)], dtype=np.uint32)

    shared_scores = electrostatic_score(query, q_chg, fits, fit_charges, fit_offsets=offsets, transform=tf_shared)
    expected_shared = [
        _esp_oracle(query, q_chg, fit_a @ rot_a.T + tf_shared[:3, 3], chg_a),
        _esp_oracle(query, q_chg, fit_b @ rot_a.T + tf_shared[:3, 3], chg_b),
    ]
    np.testing.assert_allclose(shared_scores, expected_shared, atol=2e-6)

    tf_per = np.stack([tf_shared, np.eye(4)])
    tf_per[1, :3, :3] = rot_b
    tf_per[1, :3, 3] = [-0.3, 0.5, -0.7]
    per_scores = electrostatic_score(query, q_chg, fits, fit_charges, fit_offsets=offsets, transform=tf_per)
    expected_per = [
        expected_shared[0],
        _esp_oracle(query, q_chg, fit_b @ rot_b.T + tf_per[1, :3, 3], chg_b),
    ]
    np.testing.assert_allclose(per_scores, expected_per, atol=2e-6)

    shift = np.array([1e7, -1e7, 1e7])
    q_far = query + shift
    fit_a_far = (fit_a @ rot_a.T + shift)
    inv_tf = np.eye(4)
    inv_tf[:3, :3] = rot_a.T
    inv_tf[:3, 3] = shift - rot_a.T @ shift
    far_score = electrostatic_score(q_far, q_chg, fit_a_far, chg_a, transform=inv_tf)
    np.testing.assert_allclose(far_score, [_esp_oracle(query, q_chg, fit_a, chg_a)], atol=2e-6)

    affine = np.eye(4)
    affine[:3, :3] = np.diag([1.25, 0.85, 1.1]) @ rot_a
    affine[:3, 3] = [0.2, -0.1, 0.3]
    affine_score = electrostatic_score(query, q_chg, fit_a, chg_a, transform=affine)
    np.testing.assert_allclose(
        affine_score,
        [_esp_oracle(query, q_chg, fit_a @ affine[:3, :3].T + affine[:3, 3], chg_a)],
        atol=2e-6,
    )

    overflow_tf = np.eye(4)
    overflow_tf[0, 3] = 1e40
    with pytest.raises(ValueError, match="float32"):
        electrostatic_score(query, q_chg, fit_a, chg_a, transform=overflow_tf)
