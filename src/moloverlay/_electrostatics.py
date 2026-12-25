from __future__ import annotations

from collections.abc import Iterable, Sequence
from operator import index
from typing import Literal, SupportsIndex

import numpy as np

from moloverlay import _core
from moloverlay._shapeset import _as_float64_array, _as_uint32_offsets


def electrostatic_score(
    query_coords: np.ndarray,
    query_charges: np.ndarray,
    fit_coords: np.ndarray,
    fit_charges: np.ndarray,
    *,
    fit_offsets: np.ndarray | None = None,
    transform: np.ndarray | None = None,
) -> np.ndarray:
    """Return one fixed-pose electrostatic Tanimoto score per fit conformer.

    Coordinates are in Å and charges in elementary charge units. Pass full
    atom coordinates, including any hydrogens with assigned partial charges.
    For multiple fits, concatenate their rows and pass their start and end
    offsets. ``transform`` maps fit input coordinates onto query coordinates
    and can be one ``(4, 4)`` matrix or an ``(N, 4, 4)`` array from ``overlay``.

    Scores use the ESP-Sim three-Gaussian approximation to the Coulomb
    potential. They range from -1/3 to 1. A zero denominator gives zero.
    """
    query = _as_float64_array(query_coords, "query_coords", ndim=2, ncols=3)
    fit = _as_float64_array(fit_coords, "fit_coords", ndim=2, ncols=3)
    if not len(query) or not len(fit):
        raise ValueError("electrostatic scoring requires nonempty coordinates")
    q_charge = _as_float64_array(query_charges, "query_charges", shape=(len(query),))
    f_charge = _as_float64_array(fit_charges, "fit_charges", shape=(len(fit),))
    offsets = (
        np.array([0, len(fit)], dtype=np.uint32) if fit_offsets is None else
        _as_uint32_offsets(fit_offsets, "fit_offsets", None, len(fit), strictly_increasing=True)
    )
    origin = query[0]
    n_fits = len(offsets) - 1
    counts = np.diff(offsets).astype(np.intp)
    fit_origins = fit[offsets[:-1]]
    centered_fit = fit - np.repeat(fit_origins, counts, axis=0)

    if transform is None:
        rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n_fits, 3, 3))
        trans = fit_origins - origin
        transform_mode = 1
    else:
        matrices = _as_float64_array(transform, "transform")
        if matrices.shape == (4, 4):
            if not np.allclose(matrices[3, :], [0, 0, 0, 1], atol=1e-6, rtol=0):
                raise ValueError("transform must have a homogeneous last row")
            rot_single = matrices[:3, :3]
            rot = np.broadcast_to(rot_single, (n_fits, 3, 3))
            trans = fit_origins @ rot_single.T + (matrices[:3, 3] - origin)
            is_rigid = bool(np.allclose(rot_single @ rot_single.T, np.eye(3), atol=1e-5, rtol=0))
        elif matrices.shape == (n_fits, 4, 4):
            if not np.allclose(matrices[..., 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0):
                raise ValueError("transform must have a homogeneous last row")
            rot = matrices[:, :3, :3]
            trans = np.einsum("nij,nj->ni", rot, fit_origins) + (matrices[:, :3, 3] - origin)
            gram = rot @ np.swapaxes(rot, -1, -2)
            is_rigid = bool(np.allclose(gram, np.eye(3), atol=1e-5, rtol=0))
        else:
            raise ValueError("transform must have shape (4, 4) or (N, 4, 4)")
        transform_mode = 1 if is_rigid else 2

    scale = max(np.abs(q_charge).max(), np.abs(f_charge).max()) or 1.0
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        query_points = np.column_stack([query - origin, q_charge / scale]).astype(np.float32)
        fit_points = np.column_stack([centered_fit, f_charge / scale]).astype(np.float32)
        pose_rows = np.empty((n_fits, 3, 4), dtype=np.float32)
        pose_rows[:, :, :3] = rot
        pose_rows[:, :, 3] = trans
    if (
        not np.isfinite(query_points).all()
        or not np.isfinite(fit_points).all()
        or not np.isfinite(pose_rows).all()
    ):
        raise ValueError("relative electrostatic coordinates must fit in float32")
    return _core.electrostatic_score(
        query_points,
        fit_points,
        offsets,
        transforms=pose_rows,
        transform_mode=transform_mode,
        transform_stride=1,
    )


def electrostatic_score_rdkit(
    query,
    fits,
    *,
    query_conf_id: int = -1,
    fit_conf_ids: int | Iterable[int] | Sequence[int | Iterable[int]] | None = None,
    charges: Literal["gasteiger", "mmff"] = "gasteiger",
    charge_prop: str | None = None,
    add_hs: bool | None = None,
    transform: np.ndarray | None = None,
) -> np.ndarray:
    """Compute fixed-pose ESP-Sim scores directly from RDKit molecules.

    Partial charges are assigned using Gasteiger or MMFF94 on copies with
    explicit 3D hydrogens added by default, or read from ``charge_prop``
    without modifying the input molecules.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if charges not in ("gasteiger", "mmff"):
        raise ValueError("charges must be 'gasteiger' or 'mmff'")
    if charge_prop is not None and (not isinstance(charge_prop, str) or not charge_prop):
        raise ValueError("charge_prop must be a nonempty string")
    if add_hs is None:
        should_add_hs = charge_prop is None
    elif isinstance(add_hs, (bool, np.bool_)):
        should_add_hs = bool(add_hs)
    else:
        raise ValueError("add_hs must be a boolean or None")
    if charge_prop is not None and should_add_hs:
        raise ValueError("add_hs cannot be True when reading charge_prop")

    def prepare_mol(mol, conf_selection, *, single: bool):
        if not isinstance(mol, Chem.Mol):
            raise TypeError("query and fits must be RDKit Mol objects")
        if not mol.GetNumConformers():
            raise ValueError("molecule has no conformers")
        if conf_selection is None:
            resolved = [c.GetId() for c in mol.GetConformers()]
        elif _is_int_index(conf_selection):
            resolved = [mol.GetConformer(index(conf_selection)).GetId()]
        else:
            if isinstance(conf_selection, (str, bytes, bytearray)) or not isinstance(conf_selection, Iterable):
                raise ValueError("conformer ids must be an int or an iterable of ints")
            raw_ids = list(conf_selection)
            if not raw_ids or any(not _is_int_index(c) for c in raw_ids):
                raise ValueError("conformer ids must be nonempty integers")
            resolved = [mol.GetConformer(index(c)).GetId() for c in raw_ids]
        if single and len(resolved) != 1:
            raise ValueError("query_conf_id must select one conformer")
        for cid in resolved:
            if not mol.GetConformer(cid).Is3D():
                raise ValueError(f"conformer {cid} is not 3D")

        if charge_prop is not None:
            work = mol
            atom_charges = _read_charge_prop(work, charge_prop)
        else:
            work = Chem.Mol(mol, confId=resolved[0]) if len(resolved) == 1 else Chem.Mol(mol)
            if should_add_hs and any(atom.GetTotalNumHs(includeNeighbors=False) > 0 for atom in work.GetAtoms()):
                work = Chem.AddHs(work, addCoords=True)
            atom_charges = _compute_charges(work, charges, AllChem)
        coords = [np.asarray(work.GetConformer(cid).GetPositions(), dtype=np.float64) for cid in resolved]
        return coords, atom_charges

    if not _is_int_index(query_conf_id):
        raise ValueError("query_conf_id must be an integer")
    query_coords_list, query_charges = prepare_mol(query, query_conf_id, single=True)
    query_coords = query_coords_list[0]

    if isinstance(fits, Chem.Mol):
        fit_mols = [fits]
        per_mol_cids = [fit_conf_ids]
    else:
        if isinstance(fits, (str, bytes, bytearray)) or not isinstance(fits, Iterable):
            raise TypeError("fits must be an RDKit Mol or an iterable of RDKit Mol objects")
        fit_mols = list(fits)
        if not fit_mols:
            raise ValueError("fits must contain at least one molecule")
        if fit_conf_ids is None:
            per_mol_cids = [None] * len(fit_mols)
        elif _is_int_index(fit_conf_ids) or not isinstance(fit_conf_ids, Iterable) or isinstance(fit_conf_ids, (str, bytes, bytearray)):
            raise ValueError("fit_conf_ids must have one entry per molecule when fits is a sequence")
        else:
            per_mol_cids = list(fit_conf_ids)
            if len(per_mol_cids) != len(fit_mols):
                raise ValueError("fit_conf_ids length must match fits length")

    all_fit_coords: list[np.ndarray] = []
    all_fit_charges: list[np.ndarray] = []
    fit_sizes: list[int] = []
    for mol, cids in zip(fit_mols, per_mol_cids, strict=True):
        mol_coords, mol_charges = prepare_mol(mol, cids, single=False)
        for conf_coords in mol_coords:
            all_fit_coords.append(conf_coords)
            all_fit_charges.append(mol_charges)
            fit_sizes.append(len(conf_coords))

    fit_offsets = np.concatenate([[0], np.cumsum(fit_sizes, dtype=np.uint64)])
    if fit_offsets[-1] > np.iinfo(np.uint32).max:
        raise ValueError("fit atom count exceeds uint32 range")
    return electrostatic_score(
        query_coords,
        query_charges,
        np.concatenate(all_fit_coords),
        np.concatenate(all_fit_charges),
        fit_offsets=fit_offsets.astype(np.uint32),
        transform=transform,
    )


def _is_int_index(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, SupportsIndex):
        return False
    try:
        index(value)
    except TypeError:
        return False
    return True


def _read_charge_prop(mol, charge_prop: str) -> np.ndarray:
    values = []
    for atom in mol.GetAtoms():
        if not atom.HasProp(charge_prop):
            raise ValueError(f"atom {atom.GetIdx()} is missing charge property {charge_prop!r}")
        raw = atom.GetPropsAsDict(includePrivate=True, includeComputed=True).get(charge_prop)
        if isinstance(raw, bool):
            raise ValueError(f"invalid charge property {charge_prop!r} on atom {atom.GetIdx()}")
        try:
            values.append(float(atom.GetProp(charge_prop)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid charge property {charge_prop!r} on atom {atom.GetIdx()}") from exc
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite partial charges in property {charge_prop!r}")
    return arr


def _compute_charges(mol, method: Literal["gasteiger", "mmff"], allchem) -> np.ndarray:
    if method == "gasteiger":
        allchem.ComputeGasteigerCharges(mol, throwOnParamFailure=True)
        arr = np.array([float(atom.GetProp("_GasteigerCharge")) for atom in mol.GetAtoms()], dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("non-finite Gasteiger partial charges")
        return arr
    props = allchem.MMFFGetMoleculeProperties(mol)
    if props is None:
        raise ValueError("MMFF94 parameters unavailable for molecule")
    arr = np.array([float(props.GetMMFFPartialCharge(i)) for i in range(mol.GetNumAtoms())], dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("non-finite MMFF94 partial charges")
    return arr
