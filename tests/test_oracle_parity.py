"""The unit 2 gate: the float64 oracle against RDKit ScoreMol, with the residual printed."""

import numpy as np
from rdkit.Chem import rdShapeAlign

import oracle
from metalrocs import ShapeSet


def shape_options():
    options = rdShapeAlign.ShapeInputOptions()
    options.useColors = False
    return options


def test_oracle_matches_score_mol_on_many_pairs(mols):
    shapes = ShapeSet.from_rdkit(mols, conf_ids=[0] * len(mols))
    pairs = [(i, j) for i in range(len(mols)) for j in range(i + 1, len(mols))]
    errors = []
    for i, j in pairs:
        ours = oracle.tanimoto(oracle.input_atoms(shapes, i), oracle.input_atoms(shapes, j))
        theirs, _ = rdShapeAlign.ScoreMol(
            mols[i], mols[j], shape_options(), shape_options(), 0, 0
        )
        errors.append(abs(ours - theirs))
    errors = np.array(errors)
    print(f"\n{len(pairs)} pairs, max |delta| {errors.max():.2e}, mean {errors.mean():.2e}")
    assert len(pairs) >= 20
    assert errors.max() < 1e-4
