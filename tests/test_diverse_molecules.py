import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms, rdShapeAlign
from rdkit.Geometry import Point3D

from moloverlay import ShapeSet, overlay_batch, score_batch

DIVERSE_SMILES = {
    "methane": "C",
    "water": "O",
    "ethane": "CC",
    "ethanol": "CCO",
    "acetone": "CC(=O)C",
    "macrocycle_erythromycin": (
        "CC[C@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)"
        "[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@H](N(C)C)[C@H]2O)[C@](C)(O)C[C@@H](C)"
        "C(=O)[C@H](C)[C@@H](O)[C@]1(C)O"
    ),
    "c42_alkane": "C" * 42,
    "c66_ester": "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCCCCCCCCCCCCCCCCCC",
    "polyphenol_peptide": (
        "Oc1ccc(cc1O)C(=O)N[C@@H](Cc1ccc(O)cc1)C(=O)N[C@@H](CC(=O)O)C(=O)"
        "N[C@@H](CCCCN)C(=O)N[C@@H](Cc1c[nH]c2ccccc12)C(=O)N[C@@H](Cc1ccc(O)cc1)C(=O)O"
    ),
    "polybasic_peptide": (
        "NCC(=O)N[C@@H](CCCCN)C(=O)N[C@@H](CCCNC(=N)N)C(=O)"
        "N[C@@H](Cc1c[nH]cn1)C(=O)N[C@@H](CCCCN)C(=O)N[C@@H](CCCNC(=N)N)C(=O)N"
    ),
    "ring3": "C1CC1C(=O)N",
    "ring4": "C1CCC1C(=O)O",
    "ring5": "c1cc[nH]c1C1CCCC1",
    "ring6": "c1ccccc1C1CCCCC1",
    "ring7": "C1CCCCCC1c1ccncc1",
    "spiro_fused": "C1CCC2(C1)CC1(CCC1)C2",
    "zwitterion": "[NH3+]CC(=O)[O-]",
    "guanidinium_sulfonamide": "NC(=[NH2+])NCCCCS(=O)(=O)Nc1ccc(P(=O)([O-])[O-])cc1",
    "quat_ammonium": "C[N+](C)(C)CCCCCCCCCC",
    "boron": "OB(O)c1ccccc1",
    "silicon": "C[Si](C)(C)Oc1ccccc1",
    "germanium": "C[Ge](C)(C)C",
    "arsenic": "C[As](C)c1ccccc1",
    "tin": "C[Sn](C)(C)C",
    "tellurium": "C[Te]c1ccccc1",
    "poly_yne": "C#CC#CC#CC#CC",
    "coronene": "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",
    "adamantane": "C1C2CC3CC1CC(C2)C3",
    "cubane": "C12C3C4C1C5C2C3C45",
    "tetrabromide": "C(Br)(Br)(Br)Br",
}

STRESS_QUERY_NAMES = (
    "methane",
    "water",
    "c66_ester",
    "polyphenol_peptide",
    "polybasic_peptide",
    "macrocycle_erythromycin",
    "cubane",
    "coronene",
    "poly_yne",
    "zwitterion",
    "guanidinium_sulfonamide",
    "boron",
    "tin",
    "tellurium",
    "argon",
)


def _single_atom(symbol: str, xyz: tuple[float, float, float]) -> Chem.Mol:
    mol = Chem.MolFromSmiles(f"[{symbol}]")
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.SetAtomPosition(0, Point3D(*xyz))
    conf.Set3D(True)
    mol.AddConformer(conf)
    return mol


@pytest.fixture(scope="module")
def diverse_mols() -> dict[str, Chem.Mol]:
    out = {}
    for name, smiles in DIVERSE_SMILES.items():
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xF00D
        params.useRandomCoords = True
        AllChem.EmbedMultipleConfs(mol, 2, params)
        assert mol.GetNumConformers() == 2, name
        out[name] = mol
    out["argon"] = _single_atom("Ar", (0.0, 0.0, 0.0))
    return out


def test_diverse_molecules_match_rdkit_prepared_shapes(diverse_mols):
    names = list(diverse_mols)
    shapes = ShapeSet.from_rdkit([diverse_mols[n] for n in names])

    atom_counts = np.diff(shapes.offsets)
    feature_counts = np.diff(shapes.feature_offsets)
    assert atom_counts.min() == 1
    assert atom_counts.max() > 64
    assert feature_counts.max() > 32
    assert all(np.bincount(shapes.features[:, 3].astype(int), minlength=6)[1:] > 0)

    for k in range(len(shapes)):
        name = names[int(shapes.mol_index[k])]
        mol = diverse_mols[name]
        cid = int(shapes.conf_id[k])
        prepared = rdShapeAlign.PrepareConformer(mol, cid)
        atoms = shapes.atoms[shapes.offsets[k] : shapes.offsets[k + 1]]
        features = shapes.features[shapes.feature_offsets[k] : shapes.feature_offsets[k + 1]]
        expected_xyz = np.reshape(prepared.coord, (-1, 3))
        n_atoms = len(atoms)

        np.testing.assert_allclose(atoms[:, :3].mean(axis=0), 0.0, atol=1e-5, err_msg=name)
        cov = atoms[:, :3].T @ atoms[:, :3]
        assert np.max(np.abs(cov - np.diag(np.diag(cov)))) < 1e-4, name
        expected_cov = expected_xyz[:n_atoms].T @ expected_xyz[:n_atoms]
        np.testing.assert_allclose(np.diag(cov), np.diag(expected_cov), atol=1e-3, rtol=1e-5, err_msg=name)

        rd_rot = np.asarray(rdMolTransforms.ComputeCanonicalTransform(mol.GetConformer(cid)))[:3, :3]
        rot = rd_rot @ shapes.frame[k, :3, :3]
        assert abs(np.linalg.det(rot) - 1.0) < 1e-5, name
        np.testing.assert_allclose(atoms[:, :3] @ rot.T, expected_xyz[:n_atoms], atol=1e-5, err_msg=name)
        np.testing.assert_allclose(atoms[:, 3], prepared.alpha_vector[:n_atoms], rtol=1e-6, err_msg=name)
        assert shapes.self_overlap[k] == pytest.approx(prepared.sov, rel=1e-4), name

        assert features[:, 3].tolist() == list(prepared.atom_type_vector)[n_atoms:], name
        if len(features):
            np.testing.assert_allclose(prepared.alpha_vector[n_atoms:], 1.9999715, rtol=1e-5, err_msg=name)
            np.testing.assert_allclose(features[:, :3] @ rot.T, expected_xyz[n_atoms:], atol=1e-5, err_msg=name)
            assert shapes.self_color[k] == pytest.approx(prepared.sof, rel=1e-4), name
        else:
            assert shapes.self_color[k] == 0.0, name


def test_diverse_molecules_fixed_pose_score_matches_rdkit(diverse_mols):
    names = list(diverse_mols)
    database = ShapeSet.from_rdkit([diverse_mols[n] for n in names])
    query_names = list(STRESS_QUERY_NAMES)
    queries = ShapeSet.from_rdkit([diverse_mols[n] for n in query_names], conf_ids=[0] * len(query_names))
    result = score_batch(queries, database)

    colors = rdShapeAlign.ShapeInputOptions()
    for qi, qname in enumerate(query_names):
        qmol = diverse_mols[qname]
        for k in range(len(database)):
            dname = names[int(database.mol_index[k])]
            cid = int(database.conf_id[k])
            shape, color = rdShapeAlign.ScoreMol(qmol, diverse_mols[dname], colors, colors, 0, cid)
            assert abs(result.shape_tanimoto[qi, k] - shape) < 1e-4, f"{qname} vs {dname}"
            if np.isnan(color):
                assert result.color_tanimoto[qi, k] == 0.0, f"{qname} vs {dname}"
            else:
                assert abs(result.color_tanimoto[qi, k] - color) < 1e-4, f"{qname} vs {dname}"

    origin = _single_atom("Ar", (0.0, 0.0, 0.0))
    inside = _single_atom("Ar", (4.49, 0.0, 0.0))
    outside = _single_atom("Ar", (4.51, 0.0, 0.0))
    cutoff_scores = score_batch(ShapeSet.from_rdkit([origin]), ShapeSet.from_rdkit([inside, outside]))
    assert cutoff_scores.shape_tanimoto[0, 0] > 0.0
    assert cutoff_scores.shape_tanimoto[0, 1] == 0.0
    expected_inside, _ = rdShapeAlign.ScoreMol(origin, inside, colors, colors, 0, 0)
    expected_outside, _ = rdShapeAlign.ScoreMol(origin, outside, colors, colors, 0, 0)
    assert abs(cutoff_scores.shape_tanimoto[0, 0] - expected_inside) < 1e-4
    assert expected_outside == 0.0


def _assert_diverse_overlay_parity(diverse_mols, names, database, query_names, batch, opt_param: float, score_stride: int):
    colors = rdShapeAlign.ShapeInputOptions()
    ours, theirs = [], []
    for qi, qname in enumerate(query_names):
        qmol = diverse_mols[qname]
        reference = rdShapeAlign.PrepareConformer(qmol, 0)
        for k in range(len(database)):
            dname = names[int(database.mol_index[k])]
            cid = int(database.conf_id[k])
            dmol = diverse_mols[dname]
            probe = rdShapeAlign.PrepareConformer(dmol, cid)
            al_shape, al_color = rdShapeAlign.AlignShapes(
                reference, probe, opt_param=opt_param
            )[:2]
            rdkit_dropped = opt_param == 0.0 and al_shape == 0.0 and al_color == 0.0
            if k % score_stride == 0 or rdkit_dropped:
                moved = Chem.Mol(dmol)
                rdMolTransforms.TransformConformer(
                    moved.GetConformer(cid), batch.transform[qi, k].astype(np.float64)
                )
                sc_shape, sc_color = rdShapeAlign.ScoreMol(qmol, moved, colors, colors, 0, cid)
                assert abs(sc_shape - batch.shape_tanimoto[qi, k]) < 1e-3, f"{qname} vs {dname}"
                if np.isnan(sc_color):
                    assert batch.color_tanimoto[qi, k] == 0.0, f"{qname} vs {dname}"
                else:
                    assert abs(sc_color - batch.color_tanimoto[qi, k]) < 1e-3, f"{qname} vs {dname}"
            if rdkit_dropped:
                assert batch.color_tanimoto[qi, k] < 1e-6
                assert batch.shape_tanimoto[qi, k] > 0.0
                assert np.isfinite(batch.transform[qi, k]).all()
                continue
            ours.append((float(batch.shape_tanimoto[qi, k]), float(batch.color_tanimoto[qi, k])))
            theirs.append((float(al_shape), float(al_color)))

    if opt_param > 0.0:
        assert len(ours) == len(query_names) * len(database)
    else:
        assert len(ours) >= 880

    delta = np.array(ours) - np.array(theirs)
    matched = np.abs(delta) < 1e-4
    print(
        f"\n{len(delta)} diverse stress pairs (opt={opt_param}); within 1e-4: shape {matched[:, 0].mean():.1%},"
        f" color {matched[:, 1].mean():.1%}; max |delta| shape {np.abs(delta[:, 0]).max():.2e},"
        f" color {np.abs(delta[:, 1]).max():.2e}"
    )
    assert matched[:, 0].mean() >= 0.98
    assert np.mean(delta[:, 0] >= -1e-3) >= 0.99
    assert matched[:, 1].mean() >= 0.95
    assert np.mean(np.abs(delta[:, 1]) < 3e-3) >= 0.99


def test_diverse_molecules_overlay_batch_matches_rdkit(diverse_mols):
    names = list(diverse_mols)
    database = ShapeSet.from_rdkit([diverse_mols[n] for n in names])
    query_names = list(STRESS_QUERY_NAMES)
    queries = ShapeSet.from_rdkit([diverse_mols[n] for n in query_names], conf_ids=[0] * len(query_names))
    batch = overlay_batch(queries, database)

    assert np.isfinite(batch.shape_tanimoto).all()
    assert np.isfinite(batch.color_tanimoto).all()
    assert np.all((batch.shape_tanimoto >= 0.0) & (batch.shape_tanimoto <= 1.0))
    assert np.all((batch.color_tanimoto >= 0.0) & (batch.color_tanimoto <= 1.0))

    raw_union = (
        queries.self_overlap[:, None].astype(np.float64)
        + database.self_overlap[None, :].astype(np.float64)
        - batch.overlap.astype(np.float64)
    )
    raw_ratio = np.divide(batch.overlap, raw_union, out=np.zeros_like(raw_union), where=raw_union > 0)
    assert raw_ratio.min() >= 0.0
    assert raw_ratio.max() <= 1.0 + 1e-5

    for self_name in ("polybasic_peptide", "zwitterion"):
        qi = query_names.index(self_name)
        db_k = next(
            k
            for k in range(len(database))
            if names[int(database.mol_index[k])] == self_name and int(database.conf_id[k]) == 0
        )
        assert 0.9999 <= batch.shape_tanimoto[qi, db_k] <= 1.0
        assert 0.9999 <= batch.color_tanimoto[qi, db_k] <= 1.0

    _assert_diverse_overlay_parity(diverse_mols, names, database, query_names, batch, opt_param=1.0, score_stride=1)


@pytest.mark.parametrize("opt_param", [0.5, 0.0])
def test_diverse_molecules_opt_param_matches_rdkit(diverse_mols, opt_param):
    names = list(diverse_mols)
    database = ShapeSet.from_rdkit([diverse_mols[n] for n in names])
    query_names = list(STRESS_QUERY_NAMES)
    queries = ShapeSet.from_rdkit(
        [diverse_mols[n] for n in query_names], conf_ids=[0] * len(query_names)
    )
    batch = overlay_batch(queries, database, opt_param=opt_param)

    assert np.isfinite(batch.shape_tanimoto).all()
    assert np.isfinite(batch.color_tanimoto).all()
    assert np.all((batch.shape_tanimoto >= 0.0) & (batch.shape_tanimoto <= 1.0))
    assert np.all((batch.color_tanimoto >= 0.0) & (batch.color_tanimoto <= 1.0))
    _assert_diverse_overlay_parity(diverse_mols, names, database, query_names, batch, opt_param=opt_param, score_stride=5)
