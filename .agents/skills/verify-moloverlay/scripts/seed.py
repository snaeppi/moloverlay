#!/usr/bin/env python3
"""Write the small SDF library and query used by the verification journeys."""

import argparse
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem


def embed(smiles: str, name: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=42) < 0:
        raise RuntimeError(f"Could not embed {name}")
    mol = Chem.RemoveHs(mol)
    mol.SetProp("_Name", name)
    return mol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Existing verification scratch directory")
    directory = parser.parse_args().directory

    query = embed("CC[C@H](O)CO", "query-diol")
    match = Chem.Mol(query)
    match.SetProp("_Name", "matched-diol")
    conformer = match.GetConformer()
    for index, (x, y, z) in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(index, (x + 8, y - 3, z + 2))

    with Chem.SDWriter(str(directory / "query.sdf")) as writer:
        writer.write(query)
    with Chem.SDWriter(str(directory / "library.sdf")) as writer:
        writer.write(embed("C1CCCCC1", "cyclohexane"))
        writer.write(match)
        writer.write(embed("CCC", "propane"))


if __name__ == "__main__":
    main()
