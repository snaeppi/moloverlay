from __future__ import annotations

import functools
import math
import os
import tempfile
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from metalrocs import _core

P = 2.7
KAPPA = math.pi / (4 * math.pi / (3 * P)) ** (2 / 3)
_FORMAT_MAGIC = np.frombuffer(b"MROCS001", dtype=np.uint8)
_FORMAT_VERSION = 1
_MAX_FEATURE_TYPE = 31

# Bondi radii from RDKit External/pubchem_shape/PubChemShape.cpp, keyed by atomic number.
BONDI_RADII = {
    2: 1.40, 3: 1.81, 4: 1.53, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    10: 1.54, 11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80, 16: 1.80,
    17: 1.75, 18: 1.88, 19: 2.75, 20: 2.31, 31: 1.87, 32: 2.11, 33: 1.85,
    34: 1.90, 35: 1.83, 36: 2.02, 37: 3.03, 38: 2.49, 49: 1.93, 50: 2.17,
    51: 2.06, 52: 2.06, 53: 1.98, 54: 2.16, 55: 3.43, 56: 2.68, 81: 1.96,
    82: 2.02, 83: 2.07, 84: 1.97, 85: 2.02, 86: 2.20, 87: 3.48, 88: 2.83,
}

# Color feature SMARTS from RDKit External/pubchem_shape/PubChemShape.cpp, after
# Gobbi and Poppinger. Every match of every pattern is one feature, and family i
# here is feature type i + 1.
FEATURE_SMARTS = {
    "donor": ("[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]",),
    "acceptor": (
        "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=[O,N,P,S])]),"
        "n&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]",
    ),
    "ring": (
        "[r]1[r][r]1",
        "[r]1[r][r][r]1",
        "[r]1[r][r][r][r]1",
        "[r]1[r][r][r][r][r]1",
        "[r]1[r][r][r][r][r][r]1",
    ),
    "basic": (
        "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),"
        "$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))])]",
    ),
    "acidic": ("[$([C,S](=[O,S,P])-[O;H1,-1])]",),
}


@dataclass(frozen=True, eq=False)
class ShapeSet:
    """Conformers packed into flat arrays, resident on the GPU.

    Conformer ``k`` owns ``atoms[offsets[k]:offsets[k + 1]]``. Each atom row is
    ``x, y, z, alpha`` in the conformer's inertial frame, and ``frame[k]`` maps
    that frame back to the input coordinates. It also owns color features
    ``features[feature_offsets[k]:feature_offsets[k + 1]]``, each a row of
    ``x, y, z, type`` in the same frame.
    """

    atoms: np.ndarray
    offsets: np.ndarray
    self_overlap: np.ndarray
    features: np.ndarray
    feature_offsets: np.ndarray
    self_color: np.ndarray
    frame: np.ndarray
    mol_index: np.ndarray
    conf_id: np.ndarray
    degenerate_axes: np.ndarray
    _gpu: _core.Shapes

    def __post_init__(self) -> None:
        for field_name in (
            "atoms",
            "offsets",
            "self_overlap",
            "features",
            "feature_offsets",
            "self_color",
            "frame",
            "mol_index",
            "conf_id",
            "degenerate_axes",
        ):
            getattr(self, field_name).flags.writeable = False

    def __len__(self) -> int:
        return len(self.self_overlap)

    @classmethod
    def from_arrays(
        cls,
        coords: np.ndarray,
        radii: np.ndarray,
        offsets: np.ndarray | None = None,
        *,
        feature_coords: np.ndarray | None = None,
        feature_types: np.ndarray | None = None,
        feature_offsets: np.ndarray | None = None,
        mol_index: np.ndarray | None = None,
        conf_id: np.ndarray | None = None,
    ) -> ShapeSet:
        """Build a GPU-resident ShapeSet from raw coordinates, atom radii, and optional features."""
        coords_arr = _as_float64_array(coords, "coords", ndim=2, ncols=3)
        n_atoms = len(coords_arr)
        if n_atoms == 0:
            raise ValueError("no conformers to read")
        with np.errstate(over="ignore"):
            coords_finite = np.isfinite(coords_arr.astype(np.float32)).all()
        if not coords_finite:
            raise ValueError("coords out of supported float32 range")

        radii_arr = _as_float64_array(radii, "radii", ndim=1)
        if len(radii_arr) != n_atoms:
            raise ValueError("radii length must match coords")
        if not np.all(radii_arr > 0.0):
            raise ValueError("radii must be positive")
        with np.errstate(over="ignore", under="ignore"):
            alpha_arr = KAPPA / (radii_arr**2)
        if not np.isfinite(alpha_arr).all() or np.any((alpha_arr < 1e-12) | (alpha_arr > 1e12)):
            raise ValueError("radii out of supported float32 range")

        if offsets is None:
            atom_offsets = np.array([0, n_atoms], dtype=np.uint32)
        else:
            atom_offsets = _as_uint32_offsets(
                offsets, "offsets", None, n_atoms, strictly_increasing=True
            )
        n_confs = len(atom_offsets) - 1

        if feature_coords is None:
            if feature_types is not None or feature_offsets is not None:
                raise ValueError(
                    "feature_types and feature_offsets must be None when feature_coords is None"
                )
            feat_coords_arr = np.empty((0, 3), dtype=np.float64)
            feat_types_arr = np.empty((0,), dtype=np.int32)
            feat_offsets = np.zeros(n_confs + 1, dtype=np.uint32)
        else:
            if feature_types is None:
                raise ValueError("feature_types is required when feature_coords is provided")
            feat_coords_arr = _as_float64_array(
                feature_coords, "feature_coords", ndim=2, ncols=3
            )
            n_features = len(feat_coords_arr)
            with np.errstate(over="ignore"):
                feat_finite = not n_features or np.isfinite(feat_coords_arr.astype(np.float32)).all()
            if not feat_finite:
                raise ValueError("feature_coords out of supported float32 range")
            raw_types = _as_int_array(feature_types, "feature_types")
            if len(raw_types) != n_features:
                raise ValueError("feature_types length must match feature_coords")
            if n_features and (raw_types.min() < 1 or raw_types.max() > _MAX_FEATURE_TYPE):
                raise ValueError(f"feature_types values must be in [1, {_MAX_FEATURE_TYPE}]")
            feat_types_arr = np.ascontiguousarray(raw_types, dtype=np.int32)
            if feature_offsets is None:
                if offsets is not None:
                    raise ValueError(
                        "feature_offsets is required when offsets is provided with features"
                    )
                feat_offsets = np.array([0, n_features], dtype=np.uint32)
            else:
                feat_offsets = _as_uint32_offsets(
                    feature_offsets,
                    "feature_offsets",
                    n_confs + 1,
                    n_features,
                    strictly_increasing=False,
                )

        mol_index_arr = (
            np.arange(n_confs, dtype=np.int32)
            if mol_index is None
            else _as_int32_meta(mol_index, "mol_index", n_confs)
        )
        conf_id_arr = (
            np.zeros(n_confs, dtype=np.int32)
            if conf_id is None
            else _as_int32_meta(conf_id, "conf_id", n_confs)
        )

        atoms, features, frames, degenerate = _core.prepare_conformers(
            coords_arr, alpha_arr, atom_offsets, feat_coords_arr, feat_types_arr, feat_offsets
        )
        gpu = _core.Shapes(atoms, atom_offsets, features, feat_offsets)
        return cls(
            atoms=atoms,
            offsets=atom_offsets,
            self_overlap=gpu.self_overlap(),
            features=features,
            feature_offsets=feat_offsets,
            self_color=gpu.self_color(),
            frame=frames,
            mol_index=mol_index_arr,
            conf_id=conf_id_arr,
            degenerate_axes=degenerate,
            _gpu=gpu,
        )

    @classmethod
    def from_rdkit(
        cls,
        mols: Iterable,
        conf_ids: Sequence[int | Iterable[int]] | None = None,
        color: bool = True,
    ) -> ShapeSet:
        """Read the heavy atoms and color features of RDKit molecules.

        ``conf_ids[i]`` is one conformer id or several for ``mols[i]``. With no
        ``conf_ids``, every conformer of every molecule is read. With
        ``color=False``, no color features are read, as with RDKit
        ``ShapeInputOptions.useColors = False``.
        """
        mol_list = list(mols)
        if conf_ids is not None and len(conf_ids) != len(mol_list):
            raise ValueError(
                f"conf_ids length ({len(conf_ids)}) must match mols length ({len(mol_list)})"
            )

        coords, radii, sizes, mol_index, conf_id = [], [], [], [], []
        feat_coords, feat_types, feat_sizes = [], [], []
        patterns = _feature_patterns() if color else []
        for i, mol in enumerate(mol_list):
            heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
            if not heavy:
                raise ValueError(f"molecule {i} has no heavy atoms")
            for a in heavy:
                if a.GetAtomicNum() not in BONDI_RADII:
                    raise ValueError(
                        f"molecule {i}: no radius for element {a.GetSymbol()}"
                    )
            index = [a.GetIdx() for a in heavy]
            mol_radii = np.array([BONDI_RADII[a.GetAtomicNum()] for a in heavy], dtype=np.float64)
            weights, types = _feature_weights(mol, index, patterns)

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
                pos = conf.GetPositions()[index]
                coords.append(pos)
                radii.append(mol_radii)
                sizes.append(len(index))
                if color:
                    if types:
                        feat_coords.append(weights @ pos)
                        feat_types.append(types)
                    feat_sizes.append(len(types))
                mol_index.append(i)
                conf_id.append(cid)

        if not coords:
            raise ValueError("no conformers to read")
        all_coords = np.concatenate(coords)
        all_radii = np.concatenate(radii)
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32)
        if color:
            all_feat_coords = (
                np.concatenate(feat_coords) if feat_coords else np.empty((0, 3), dtype=np.float64)
            )
            all_feat_types = (
                np.concatenate(feat_types) if feat_types else np.empty((0,), dtype=np.int32)
            )
            feat_offsets = np.concatenate([[0], np.cumsum(feat_sizes)]).astype(np.uint32)
        else:
            all_feat_coords = None
            all_feat_types = None
            feat_offsets = None

        return cls.from_arrays(
            all_coords,
            all_radii,
            offsets,
            feature_coords=all_feat_coords,
            feature_types=all_feat_types,
            feature_offsets=feat_offsets,
            mol_index=np.array(mol_index, dtype=np.int32),
            conf_id=np.array(conf_id, dtype=np.int32),
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write this ShapeSet atomically to a binary archive."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=".metalrocs-", suffix=".tmp", delete=False
            ) as f:
                tmp_path = Path(f.name)
                np.savez(
                    f,
                    format_magic=_FORMAT_MAGIC,
                    format_version=np.array([_FORMAT_VERSION], dtype=np.uint32),
                    atoms=self.atoms,
                    offsets=self.offsets,
                    self_overlap=self.self_overlap,
                    features=self.features,
                    feature_offsets=self.feature_offsets,
                    self_color=self.self_color,
                    frame=self.frame,
                    mol_index=self.mol_index,
                    conf_id=self.conf_id,
                    degenerate_axes=self.degenerate_axes,
                )
                f.flush()
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ShapeSet:
        """Load a ShapeSet archive written by ``ShapeSet.save`` and upload it to the GPU."""
        target = Path(path)
        with target.open("rb") as f:
            if not zipfile.is_zipfile(f):
                raise ValueError(f"corrupt ShapeSet archive: {target}")
            f.seek(0)
            try:
                with np.load(f, allow_pickle=False) as archive:
                    required = {
                        "format_magic",
                        "format_version",
                        "atoms",
                        "offsets",
                        "self_overlap",
                        "features",
                        "feature_offsets",
                        "self_color",
                        "frame",
                        "mol_index",
                        "conf_id",
                        "degenerate_axes",
                    }
                    missing = required - set(archive.files)
                    if missing:
                        raise ValueError(f"ShapeSet archive missing fields: {sorted(missing)}")

                    magic = archive["format_magic"]
                    if magic.dtype != np.uint8 or not np.array_equal(magic, _FORMAT_MAGIC):
                        raise ValueError("invalid ShapeSet archive magic")
                    version = archive["format_version"]
                    if (
                        version.shape != (1,)
                        or not np.issubdtype(version.dtype, np.integer)
                        or int(version[0]) != _FORMAT_VERSION
                    ):
                        raise ValueError(f"unsupported ShapeSet format version: {version!r}")

                    atoms = _checked_archive_array(archive["atoms"], "atoms", np.float32, (4,))
                    if not np.all((atoms[:, 3] >= 1e-12) & (atoms[:, 3] <= 1e12)):
                        raise ValueError("invalid atom alpha values in ShapeSet archive")
                    features = _checked_archive_array(
                        archive["features"], "features", np.float32, (4,)
                    )
                    offsets = _as_uint32_offsets(
                        archive["offsets"], "offsets", None, len(atoms), strictly_increasing=True
                    )
                    n_confs = len(offsets) - 1
                    feature_offsets = _as_uint32_offsets(
                        archive["feature_offsets"],
                        "feature_offsets",
                        n_confs + 1,
                        len(features),
                        strictly_increasing=False,
                    )
                    self_overlap = _checked_archive_array(
                        archive["self_overlap"], "self_overlap", np.float32, length=n_confs
                    )
                    if not np.all(self_overlap > 0.0):
                        raise ValueError("archive field self_overlap must be positive")
                    self_color = _checked_archive_array(
                        archive["self_color"], "self_color", np.float32, length=n_confs
                    )
                    if not np.all(self_color >= 0.0):
                        raise ValueError("archive field self_color must be non-negative")
                    frame = _checked_archive_array(
                        archive["frame"], "frame", np.float32, (4, 4), length=n_confs
                    )
                    mol_index = _checked_archive_array(
                        archive["mol_index"], "mol_index", np.int32, length=n_confs
                    )
                    conf_id = _checked_archive_array(
                        archive["conf_id"], "conf_id", np.int32, length=n_confs
                    )
                    degenerate_axes = _checked_archive_array(
                        archive["degenerate_axes"],
                        "degenerate_axes",
                        np.bool_,
                        length=n_confs,
                    )
            except (zipfile.BadZipFile, EOFError) as exc:
                raise ValueError(f"corrupt ShapeSet archive: {target}") from exc

        if len(features):
            ftypes = features[:, 3]
            if not (
                np.all(np.floor(ftypes) == ftypes)
                and np.all((ftypes >= 1) & (ftypes <= _MAX_FEATURE_TYPE))
            ):
                raise ValueError("invalid feature type values in ShapeSet archive")

        gpu = _core.Shapes(atoms, offsets, features, feature_offsets)
        return cls(
            atoms=atoms,
            offsets=offsets,
            self_overlap=self_overlap,
            features=features,
            feature_offsets=feature_offsets,
            self_color=self_color,
            frame=frame,
            mol_index=mol_index,
            conf_id=conf_id,
            degenerate_axes=degenerate_axes,
            _gpu=gpu,
        )


def _as_float64_array(
    value: np.ndarray, name: str, *, ndim: int, ncols: int | None = None
) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must be a real numeric array")
    if arr.ndim != ndim or (ncols is not None and arr.shape[1] != ncols):
        raise ValueError(f"{name} has invalid shape {arr.shape}")
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _as_int_array(value: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be a 1D integer array")
    return arr


def _as_uint32_offsets(
    value: np.ndarray,
    name: str,
    expected_len: int | None,
    expected_end: int,
    *,
    strictly_increasing: bool,
) -> np.ndarray:
    snap = np.array(_as_int_array(value, name), order="C", copy=True)
    if len(snap) < 2 or (expected_len is not None and len(snap) != expected_len):
        raise ValueError(f"{name} has invalid length {len(snap)}")
    if snap.min() < 0 or snap.max() > np.iinfo(np.uint32).max:
        raise ValueError(f"{name} values out of uint32 range")
    out = snap if snap.dtype == np.uint32 else np.ascontiguousarray(snap, dtype=np.uint32)
    if int(out[0]) != 0 or int(out[-1]) != expected_end:
        raise ValueError(f"{name} must start at 0 and end at {expected_end}")
    diffs = np.diff(out.astype(np.int64))
    ok = np.all(diffs > 0) if strictly_increasing else np.all(diffs >= 0)
    if not ok:
        raise ValueError(f"{name} has invalid monotonic order")
    return out


def _as_int32_meta(value: np.ndarray, name: str, length: int) -> np.ndarray:
    snap = np.array(_as_int_array(value, name), order="C", copy=True)
    if len(snap) != length:
        raise ValueError(f"{name} length ({len(snap)}) must equal {length}")
    info = np.iinfo(np.int32)
    if length and (snap.min() < info.min or snap.max() > info.max):
        raise ValueError(f"{name} values out of int32 range")
    return snap if snap.dtype == np.int32 else np.ascontiguousarray(snap, dtype=np.int32)


def _checked_archive_array(
    arr: np.ndarray,
    name: str,
    dtype: type,
    tail_shape: tuple[int, ...] = (),
    length: int | None = None,
) -> np.ndarray:
    if arr.dtype != dtype:
        raise ValueError(f"archive field {name} has dtype {arr.dtype}, expected {dtype}")
    if arr.ndim != 1 + len(tail_shape) or arr.shape[1:] != tail_shape:
        raise ValueError(f"archive field {name} has shape {arr.shape}")
    if length is not None and arr.shape[0] != length:
        raise ValueError(f"archive field {name} has length {arr.shape[0]}, expected {length}")
    out = np.ascontiguousarray(arr)
    if np.issubdtype(dtype, np.floating) and not np.isfinite(out).all():
        raise ValueError(f"archive field {name} contains non-finite values")
    return out


@functools.cache
def _feature_patterns() -> list:
    from rdkit import Chem

    return [[Chem.MolFromSmarts(s) for s in family] for family in FEATURE_SMARTS.values()]


def _feature_weights(mol, index: list[int], families: list) -> tuple[np.ndarray, list[int]]:
    """Each feature's weights over the heavy atoms ``index``, which average its matched atoms, and its type."""
    column = {atom: j for j, atom in enumerate(index)}
    weights, types = [], []
    for kind, patterns in enumerate(families, start=1):
        for pattern in patterns:
            for match in mol.GetSubstructMatches(pattern):
                row = np.zeros(len(index))
                row[[column[atom] for atom in match]] = 1 / len(match)
                weights.append(row)
                types.append(kind)
    return np.reshape(weights, (len(types), len(index))), types
