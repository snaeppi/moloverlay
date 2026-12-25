import numpy as np
import pytest
from rdkit import Chem

from moloverlay import ShapeSet, overlay, overlay_batch, write_aligned_sdf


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


def test_write_aligned_sdf_supports_grouped_sdf_and_concat(mols, tmp_path):
    sdf_path = tmp_path / "grouped.sdf"
    displaced = Chem.Mol(mols[0], confId=1)
    conf = displaced.GetConformer(1)
    for idx, xyz in enumerate(conf.GetPositions() + [5.0, -3.0, 2.0]):
        conf.SetAtomPosition(idx, xyz)
    with Chem.SDWriter(str(sdf_path)) as writer:
        for mol, cid, name in (
            (mols[1], 0, "other"),
            (mols[0], 0, "target"),
            (displaced, 1, "target"),
            (mols[1], 0, "tail"),
        ):
            rec = Chem.Mol(mol, confId=cid)
            rec.SetProp("_Name", name)
            writer.write(rec, confId=cid)

    flat_records = list(Chem.SDMolSupplier(str(sdf_path), removeHs=False))
    query = ShapeSet.from_rdkit([displaced], conf_ids=[1])
    grouped_full = ShapeSet.from_sdf(sdf_path, group_by="_Name")
    grouped_concat = ShapeSet.concat(list(ShapeSet.iter_sdf(sdf_path, batch_size=2, group_by="_Name")))

    for idx_pos, db in enumerate((grouped_full, grouped_concat)):
        scores = overlay(query, db)
        out = tmp_path / f"grouped_{idx_pos}.sdf"
        write_aligned_sdf(out, flat_records, db, scores, indices=[2])
        [exported] = list(Chem.SDMolSupplier(str(out), removeHs=False))
        assert exported.GetProp("_Name") == "target"
        assert exported.GetIntProp("mol_index") == int(db.mol_index[2])
        assert exported.GetIntProp("conf_id") == 1
        np.testing.assert_allclose(
            exported.GetConformer().GetPositions(),
            displaced.GetConformer(1).GetPositions(),
            atol=2e-4,
        )
