import numpy as np
import pytest
from rdkit import Chem

from metalrocs import ShapeSet, overlay, overlay_batch, write_aligned_sdf


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("reduced", [False, True])
def test_aligned_sdf_preserves_pose_scores_and_result_order(mols, tmp_path, batched, reduced):
    molecules = [Chem.Mol(mol) for mol in mols[:3]]
    for k, mol in enumerate(molecules):
        mol.SetProp("_Name", f"hit {k}")
    database = ShapeSet.from_rdkit(molecules)[[2, 4, 5, 8]]
    queries = ShapeSet.from_rdkit(molecules[:2], conf_ids=[0, 0])
    scores = overlay_batch(queries, database) if batched else overlay(queries[0], database)
    if reduced:
        scores = scores.best_per_molecule(database, by="ref_tversky_combo")

    rows = [scores.shape_tanimoto.shape[-1] - 1, 0]
    key = (1, rows) if batched else rows
    db_rows = scores.conf_index[key] if reduced else rows
    source_coords = [
        molecules[database.mol_index[k]].GetConformer(int(database.conf_id[k])).GetPositions()
        for k in db_rows
    ]
    path = tmp_path / "hits.sdf"
    write_aligned_sdf(path, molecules, database, scores, query_index=1 if batched else None, indices=rows)
    hits = list(Chem.SDMolSupplier(str(path), removeHs=False))
    assert len(hits) == len(rows)
    for i, (hit, k, coords) in enumerate(zip(hits, db_rows, source_coords)):
        mol_index, conf_id = int(database.mol_index[k]), int(database.conf_id[k])
        transform = scores.transform[key][i]
        expected = coords @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_allclose(hit.GetConformer().GetPositions(), expected, atol=5.1e-5, rtol=0)
        assert hit.GetProp("_Name") == f"hit {mol_index}"
        assert hit.GetIntProp("mol_index") == mol_index
        assert hit.GetIntProp("conf_id") == conf_id
        for prop, attr in (
            ("shape_tanimoto", "shape_tanimoto"),
            ("color_tanimoto", "color_tanimoto"),
            ("tanimoto_combo", "combo"),
            ("overlap", "overlap"),
            ("color_overlap", "color_overlap"),
            ("ref_tversky_combo", "ref_tversky_combo"),
            ("fit_tversky_combo", "fit_tversky_combo"),
            ("scaled_color", "scaled_color"),
        ):
            assert hit.GetDoubleProp(prop) == pytest.approx(getattr(scores, attr)[key][i])
        original = molecules[mol_index]
        assert not original.HasProp("shape_tanimoto")
        np.testing.assert_array_equal(original.GetConformer(conf_id).GetPositions(), coords)


def test_aligned_sdf_preserves_destination_on_invalid_input(mols, tmp_path):
    database = ShapeSet.from_rdkit(mols[:2], conf_ids=[0, 0])
    path = tmp_path / "hits.sdf"
    path.write_text("existing")

    with pytest.raises(ValueError, match="requires scores with transforms"):
        write_aligned_sdf(path, mols, database, overlay(database[0], database, scores_only=True))
    with pytest.raises(ValueError, match="query_index is required"):
        write_aligned_sdf(path, mols, database, overlay_batch(database, database))

    scores = overlay(database[0], database)
    with pytest.raises(ValueError, match="missing molecule for mol_index 1"):
        write_aligned_sdf(path, {0: mols[0]}, database, scores)
    with pytest.raises(ValueError, match="heavy-atom count for mol_index 0"):
        write_aligned_sdf(path, mols[1::-1], database, scores.best_per_molecule(database))
    assert path.read_text() == "existing"

    write_aligned_sdf(path, {0: mols[0]}, database, scores, indices=[0])
    assert len(Chem.SDMolSupplier(str(path))) == 1
