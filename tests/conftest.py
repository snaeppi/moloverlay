import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdShapeAlign

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1CCC[C@H]1c1cccnc1",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
    "O=C(O)c1ccccc1Nc1cccc(C(F)(F)F)c1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "Clc1ccc(cc1)C(c1ccccc1)N1CCN(CC1)CCOCC(=O)O",
    "CN1CCN(CC1)c1ccc2nc(sc2c1)N",
    "Brc1ccc(cc1)C(=O)NCCO",
    "Ic1ccc(O)cc1",
    "COP(=S)(OC)Oc1ccc(cc1)[N+](=O)[O-]",
    "CS(=O)(=O)Nc1ccc(cc1)C(=O)CN",
    "c1ccc2c(c1)ccc1ccccc12",
    "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    "CCCCCCCCCC(=O)O",
    "C1CC2CCC1C2",
    "FC(F)(F)c1ccccc1",
    "CC1=C(C(=O)OC)C(c2ccccc2[N+](=O)[O-])C(C(=O)OC)=C(C)N1",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "N#Cc1ccc(cc1)C#N",
    "CC(=O)NC1=CC=C(O)C=C1",
    "O=C1CCCN1",
    "CCOC(=O)C1=C(C)NC(C)=C(C1c1cccc(Cl)c1Cl)C(=O)OC",
    "C[Se]c1ccccc1",
]


def shape_only():
    options = rdShapeAlign.ShapeInputOptions()
    options.useColors = False
    return options


def embed(smiles: str, n_confs: int, seed: int = 0xF00D):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    AllChem.EmbedMultipleConfs(mol, n_confs, params)
    return mol


@pytest.fixture(scope="session")
def mols():
    return [embed(s, 3) for s in SMILES]
