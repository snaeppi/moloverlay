"""ETKDGv3 conformers for the benchmark sets, cached in benchmarks/.cache/."""

import hashlib
import pickle
import sys
from pathlib import Path

import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem

HERE = Path(__file__).parent
N_CONFS = 10
SEED = 0xF00D


def load(name: str) -> list[Chem.Mol]:
    """Molecules of data/<name>.smi with up to N_CONFS conformers each. Molecules that fail to embed are dropped."""
    smi = (HERE / "data" / f"{name}.smi").read_bytes()
    key = hashlib.sha256(smi + f"{N_CONFS} {SEED} {rdkit.__version__}".encode()).hexdigest()[:12]
    cache = HERE / ".cache" / f"{name}-{key}.pkl"
    if cache.exists():
        return [Chem.Mol(b) for b in pickle.loads(cache.read_bytes())]

    mols = []
    for line in smi.decode().splitlines():
        smiles, name_ = line.split()
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        mol.SetProp("_Name", name_)
        params = AllChem.ETKDGv3()
        params.randomSeed = SEED
        params.numThreads = 0
        AllChem.EmbedMultipleConfs(mol, N_CONFS, params)
        if mol.GetNumConformers():
            mols.append(mol)
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(pickle.dumps([m.ToBinary() for m in mols]))
    return mols


if __name__ == "__main__":
    for name in sys.argv[1:] or ["queries", "database"]:
        mols = load(name)
        print(f"{name}: {len(mols)} molecules, {sum(m.GetNumConformers() for m in mols)} conformers")
