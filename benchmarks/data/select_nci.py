"""Write database.smi and queries.smi from the NCI subset that ships with RDKit.

Run once with `uv run python benchmarks/data/select_nci.py`. The outputs are committed.
"""

from pathlib import Path

from rdkit import Chem, RDConfig

ELEMENTS = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
DATABASE_SIZE = 1500
QUERY_SIZES = (15, 22, 30)

here = Path(__file__).parent
source = Path(RDConfig.RDDataDir) / "NCI" / "first_5K.smi"

usable = []
for line in source.read_text().splitlines():
    smiles, name = line.split()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or "." in smiles:
        continue
    if not 10 <= mol.GetNumHeavyAtoms() <= 40:
        continue
    if not {a.GetSymbol() for a in mol.GetAtoms()} <= ELEMENTS:
        continue
    usable.append((Chem.MolToSmiles(mol), name, mol.GetNumHeavyAtoms()))

database = usable[:DATABASE_SIZE]
rest = usable[DATABASE_SIZE:]
queries = [next(m for m in rest if m[2] == size) for size in QUERY_SIZES]

for path, rows in [(here / "database.smi", database), (here / "queries.smi", queries)]:
    path.write_text("".join(f"{smiles}\tNCI{name}\n" for smiles, name, _ in rows))
    print(f"{path.name}: {len(rows)} molecules")
