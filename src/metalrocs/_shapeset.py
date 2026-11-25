from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from metalrocs import _core

P = 2.7
KAPPA = math.pi / (4 * math.pi / (3 * P)) ** (2 / 3)

# Bondi radii from RDKit External/pubchem_shape/PubChemShape.cpp, keyed by atomic number.
BONDI_RADII = {
    2: 1.40, 3: 1.81, 4: 1.53, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    10: 1.54, 11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80, 16: 1.80,
    17: 1.75, 18: 1.88, 19: 2.75, 20: 2.31, 31: 1.87, 32: 2.11, 33: 1.85,
    34: 1.90, 35: 1.83, 36: 2.02, 37: 3.03, 38: 2.49, 49: 1.93, 50: 2.17,
    51: 2.06, 52: 2.06, 53: 1.98, 54: 2.16, 55: 3.43, 56: 2.68, 81: 1.96,
    82: 2.02, 83: 2.07, 84: 1.97, 85: 2.02, 86: 2.20, 87: 3.48, 88: 2.83,
}

# pubchem-align3d tries 16 start poses instead of 4 when the ratio of two
# principal second moments of either shape is above 0.85**2.
_QRAT_THRESHOLD = np.float32(0.7225)


@dataclass(frozen=True, eq=False)
class ShapeSet:
    """Conformers packed into flat arrays, resident on the GPU.

    Conformer ``k`` owns ``atoms[offsets[k]:offsets[k + 1]]``. Each atom row is
    ``x, y, z, alpha`` in the conformer's inertial frame, and ``frame[k]`` maps
    that frame back to the input coordinates.
    """

    atoms: np.ndarray
    offsets: np.ndarray
    self_overlap: np.ndarray
    frame: np.ndarray
    mol_index: np.ndarray
    conf_id: np.ndarray
    degenerate_axes: np.ndarray
    _gpu: _core.Shapes

    def __len__(self) -> int:
        return len(self.self_overlap)

    @classmethod
    def from_rdkit(
        cls,
        mols: Sequence,
        conf_ids: Sequence[int | Iterable[int]] | None = None,
    ) -> ShapeSet:
        """Read the heavy atoms of RDKit molecules.

        ``conf_ids[i]`` is one conformer id or several for ``mols[i]``. With no
        ``conf_ids``, every conformer of every molecule is read.
        """
        from rdkit.Chem import rdMolTransforms

        atoms, sizes, frames, mol_index, conf_id = [], [], [], [], []
        for i, mol in enumerate(mols):
            heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
            if not heavy:
                raise ValueError(f"molecule {i} has no heavy atoms")
            for a in heavy:
                if a.GetAtomicNum() not in BONDI_RADII:
                    raise ValueError(
                        f"molecule {i}: no radius for element {a.GetSymbol()}"
                    )
            index = [a.GetIdx() for a in heavy]
            radius = np.array([BONDI_RADII[a.GetAtomicNum()] for a in heavy])
            alpha = KAPPA / radius**2

            if conf_ids is None:
                ids = [c.GetId() for c in mol.GetConformers()]
            elif isinstance(conf_ids[i], (int, np.integer)):
                ids = [int(conf_ids[i])]
            else:
                ids = [int(c) for c in conf_ids[i]]

            for cid in ids:
                conf = mol.GetConformer(cid)
                if not conf.Is3D():
                    raise ValueError(f"molecule {i} conformer {cid} is not 3D")
                canonical = np.asarray(rdMolTransforms.ComputeCanonicalTransform(conf))
                rot, shift = canonical[:3, :3], canonical[:3, 3]
                xyz = conf.GetPositions()[index] @ rot.T + shift
                center = xyz.mean(axis=0)
                frame = np.eye(4)
                frame[:3, :3] = rot.T
                frame[:3, 3] = rot.T @ (center - shift)
                atoms.append(np.column_stack([xyz - center, alpha]))
                sizes.append(len(index))
                frames.append(frame)
                mol_index.append(i)
                conf_id.append(cid)

        if not atoms:
            raise ValueError("no conformers to read")
        atoms = np.ascontiguousarray(np.concatenate(atoms), dtype=np.float32)
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32)
        degenerate = np.array(
            [_degenerate_axes(atoms[b:e, :3]) for b, e in zip(offsets[:-1], offsets[1:])]
        )
        gpu = _core.Shapes(atoms, offsets)
        return cls(
            atoms=atoms,
            offsets=offsets,
            self_overlap=gpu.self_overlap(),
            frame=np.array(frames, dtype=np.float32),
            mol_index=np.array(mol_index, dtype=np.int32),
            conf_id=np.array(conf_id, dtype=np.int32),
            degenerate_axes=degenerate,
            _gpu=gpu,
        )


def _degenerate_axes(xyz: np.ndarray) -> bool:
    """pubchem-align3d's ``CalculateQrat(...) > 0`` for coordinates in the inertial frame."""
    x = xyz.astype(np.float64)
    s = x.T @ x
    tensor = np.array(
        [
            [s[1, 1] + s[2, 2], s[0, 1], s[0, 2]],
            [s[0, 1], s[0, 0] + s[2, 2], s[1, 2]],
            [s[0, 2], s[1, 2], s[0, 0] + s[1, 1]],
        ]
    )
    e = np.linalg.eigvalsh(tensor).astype(np.float32)
    moments = np.sort([e[1] + e[2] - e[0], e[0] + e[2] - e[1], e[0] + e[1] - e[2]])[::-1]
    if not moments[1] > 0:
        return True
    return bool(
        moments[1] / moments[0] > _QRAT_THRESHOLD or moments[2] / moments[1] > _QRAT_THRESHOLD
    )
