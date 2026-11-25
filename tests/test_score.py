"""The unit 3 gate: fixed-pose GPU scores against the float64 oracle and RDKit ScoreMol."""

import numpy as np
import pytest
from rdkit.Chem import rdShapeAlign

import oracle
from metalrocs import ShapeSet, score


def shape_options():
    options = rdShapeAlign.ShapeInputOptions()
    options.useColors = False
    return options


def test_score_matches_oracle_and_score_mol(mols):
    database = ShapeSet.from_rdkit(mols)
    overlap_error, tanimoto_error = [], []
    for i in range(0, len(mols), 4):
        query = ShapeSet.from_rdkit([mols[i]], conf_ids=[0])
        result = score(query, database)
        for k in range(len(database)):
            j, conf = int(database.mol_index[k]), int(database.conf_id[k])
            expected = oracle.overlap(oracle.input_atoms(query, 0), oracle.input_atoms(database, k))
            overlap_error.append(abs(result.overlap[k] - expected) / expected)
            theirs, _ = rdShapeAlign.ScoreMol(mols[i], mols[j], shape_options(), shape_options(), 0, conf)
            tanimoto_error.append(abs(result.shape_tanimoto[k] - theirs))
    overlap_error, tanimoto_error = np.array(overlap_error), np.array(tanimoto_error)
    print(
        f"\n{len(overlap_error)} pairs, overlap max rel error {overlap_error.max():.2e},"
        f" Tanimoto max |delta| vs ScoreMol {tanimoto_error.max():.2e}"
    )
    assert overlap_error.max() < 1e-4
    assert tanimoto_error.max() < 1e-4


def test_query_with_several_conformers_is_rejected(mols):
    with pytest.raises(ValueError):
        score(ShapeSet.from_rdkit(mols[:2], conf_ids=[0, 0]), ShapeSet.from_rdkit(mols[:1]))
