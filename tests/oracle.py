"""Float64 reference for the shape overlap, written from the formula in docs/design.md."""

import numpy as np

P = 2.7
CUTOFF = 4.5


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """V_AB of two atom arrays whose rows are x, y, z, alpha."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d2 = ((a[:, None, :3] - b[None, :, :3]) ** 2).sum(axis=-1)
    ai, bj = a[:, None, 3], b[None, :, 3]
    s = ai + bj
    v = P**2 * (np.pi / s) ** 1.5 * (1 - ai * bj / s * d2 / 1024) ** 1024
    return float(np.where(d2 < CUTOFF**2, v, 0.0).sum())


def tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    vab = overlap(a, b)
    return vab / (overlap(a, a) + overlap(b, b) - vab)


def moved(atoms: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Atom rows with x, y, z moved by a 4x4 rigid transform."""
    t = np.asarray(transform, dtype=np.float64)
    xyz = np.asarray(atoms[:, :3], dtype=np.float64) @ t[:3, :3].T + t[:3, 3]
    return np.column_stack([xyz, atoms[:, 3]])


def input_atoms(shapes, k: int) -> np.ndarray:
    """Atoms of conformer k of a ShapeSet in the input coordinates."""
    atoms = shapes.atoms[shapes.offsets[k] : shapes.offsets[k + 1]]
    return moved(atoms, shapes.frame[k])
