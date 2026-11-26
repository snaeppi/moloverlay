import numpy as np
import pytest
from rdkit.Chem import rdShapeAlign

import oracle
from conftest import embed
from metalrocs import ShapeSet, score


def test_score_matches_oracle_and_score_mol(mols):
    database = ShapeSet.from_rdkit(mols)
    colors = rdShapeAlign.ShapeInputOptions()
    overlap_error, shape_error, color_error, color_seen = [], [], [], 0
    for i in range(0, len(mols), 4):
        query = ShapeSet.from_rdkit([mols[i]], conf_ids=[0])
        result = score(query, database)
        for k in range(len(database)):
            j, conf = int(database.mol_index[k]), int(database.conf_id[k])
            expected = oracle.overlap(oracle.input_atoms(query, 0), oracle.input_atoms(database, k))
            overlap_error.append(abs(result.overlap[k] - expected) / expected)
            shape, color = rdShapeAlign.ScoreMol(mols[i], mols[j], colors, colors, 0, conf)
            shape_error.append(abs(result.shape_tanimoto[k] - shape))
            color_error.append(abs(result.color_tanimoto[k] - color))
            color_seen += color > 0.01
    overlap_error, shape_error, color_error = map(np.array, (overlap_error, shape_error, color_error))
    print(
        f"\n{len(overlap_error)} pairs, {color_seen} with color Tanimoto above 0.01, overlap max rel error"
        f" {overlap_error.max():.2e}, max |delta| vs ScoreMol: shape {shape_error.max():.2e},"
        f" color {color_error.max():.2e}"
    )
    assert color_seen > len(color_error) / 2
    assert overlap_error.max() < 1e-4
    assert shape_error.max() < 1e-4
    assert color_error.max() < 1e-4


def test_color_is_zero_without_a_shared_feature_type():
    octane, hexane, benzene = embed("CCCCCCCC", 1), embed("CCCCCC", 1), embed("c1ccccc1", 1)
    result = score(ShapeSet.from_rdkit([octane]), ShapeSet.from_rdkit([hexane, benzene]))
    assert result.color_tanimoto.tolist() == [0.0, 0.0]
    assert np.all(result.shape_tanimoto > 0.3)


def test_query_with_several_conformers_is_rejected(mols):
    with pytest.raises(ValueError):
        score(ShapeSet.from_rdkit(mols[:2], conf_ids=[0, 0]), ShapeSet.from_rdkit(mols[:1]))
