from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO

import numpy as np

from metalrocs import _core
from metalrocs._rdkit_io import (
    BONDI_RADII,
    KAPPA,
    extract_rdkit_packed,
    extract_sdf_packed,
    iter_rdkit_packed,
    iter_sdf_packed,
)

from metalrocs._shapeset_io import REQUIRED_ARRAYS, decode_names, encode_names, load_archive, save_archive

_MAX_FEATURE_TYPE = 31


@dataclass(frozen=True, eq=False)
class ShapeSet:
    """Conformers packed into flat arrays, resident on the GPU.

    Conformer ``k`` owns ``atoms[offsets[k]:offsets[k + 1]]``. Each atom row is
    ``x, y, z, alpha`` in the conformer's inertial frame, and ``frame[k]`` maps
    that frame back to the input coordinates. It also owns color features
    ``features[feature_offsets[k]:feature_offsets[k + 1]]``, each a row of
    ``x, y, z, type`` in the same frame. ``molecule_names`` maps named
    molecules' ``mol_index`` values to names or identifiers.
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
    molecule_names: Mapping[int, str] = field(default_factory=dict)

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

        if not isinstance(self.molecule_names, Mapping):
            raise TypeError("molecule_names must map mol_index values to strings")
        names = {}
        if self.molecule_names:
            indices = set(np.unique(self.mol_index))
            for index, name in self.molecule_names.items():
                if (
                    isinstance(index, (bool, np.bool_))
                    or not isinstance(index, (int, np.integer))
                    or index not in indices
                ):
                    raise ValueError(f"molecule_names contains unknown mol_index {index!r}")
                if not isinstance(name, str):
                    raise TypeError(f"molecule name for mol_index {index} must be a string")
                names[int(index)] = name
        object.__setattr__(self, "molecule_names", MappingProxyType(names))

    def __len__(self) -> int:
        return len(self.self_overlap)

    def __getitem__(self, key) -> ShapeSet:
        n = len(self)
        if isinstance(key, bool):
            raise TypeError("boolean index must be a 1D mask, not a scalar bool")
        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += n
            if not (0 <= idx < n):
                raise IndexError(f"conformer index {key} out of bounds for size {n}")
            return self[idx : idx + 1]

        if isinstance(key, slice):
            start, stop, step = key.indices(n)
            if step == 1:
                if stop <= start:
                    raise ValueError("cannot construct an empty ShapeSet")
                a0, a1 = int(self.offsets[start]), int(self.offsets[stop])
                f0, f1 = int(self.feature_offsets[start]), int(self.feature_offsets[stop])
                atoms = np.ascontiguousarray(self.atoms[a0:a1])
                offsets = np.ascontiguousarray(
                    self.offsets[start : stop + 1] - np.uint32(a0), dtype=np.uint32
                )
                features = np.ascontiguousarray(self.features[f0:f1])
                feature_offsets = np.ascontiguousarray(
                    self.feature_offsets[start : stop + 1] - np.uint32(f0), dtype=np.uint32
                )
                sel = slice(start, stop)
            else:
                sel = np.arange(start, stop, step, dtype=np.int64)
        else:
            arr = np.asarray(key)
            if arr.dtype == np.bool_:
                if arr.ndim != 1 or len(arr) != n:
                    raise IndexError(f"boolean mask must have shape ({n},), got {arr.shape}")
                sel = np.flatnonzero(arr).astype(np.int64)
            elif np.issubdtype(arr.dtype, np.integer) and arr.ndim == 1:
                if len(arr) == 0:
                    sel = np.empty(0, dtype=np.int64)
                elif np.issubdtype(arr.dtype, np.unsignedinteger):
                    if int(arr.max()) >= n:
                        raise IndexError("conformer index out of bounds")
                    sel = arr.astype(np.int64, copy=True)
                else:
                    if int(arr.min()) < -n or int(arr.max()) >= n:
                        raise IndexError("conformer index out of bounds")
                    sel = arr.astype(np.int64, copy=True)
                    sel[sel < 0] += n
            else:
                raise IndexError(
                    "ShapeSet index must be an int, slice, 1D integer sequence, or 1D boolean mask"
                )

        if not isinstance(sel, slice):
            if len(sel) == 0:
                raise ValueError("cannot construct an empty ShapeSet")
            atoms, offsets = _core.gather_rows(self.atoms, self.offsets, sel)
            features, feature_offsets = _core.gather_rows(
                self.features, self.feature_offsets, sel
            )

        frame = np.ascontiguousarray(self.frame[sel])
        degenerate = np.ascontiguousarray(self.degenerate_axes[sel])
        self_overlap = np.ascontiguousarray(self.self_overlap[sel])
        self_color = np.ascontiguousarray(self.self_color[sel])
        mol_index = np.ascontiguousarray(self.mol_index[sel])
        names = {}
        if self.molecule_names:
            names = {i: self.molecule_names[i] for i in np.unique(mol_index) if i in self.molecule_names}
        gpu = _core.Shapes(
            atoms,
            offsets,
            features,
            feature_offsets,
            frame,
            degenerate,
            self_overlap,
            self_color,
        )
        return ShapeSet(
            atoms=atoms,
            offsets=offsets,
            self_overlap=self_overlap,
            features=features,
            feature_offsets=feature_offsets,
            self_color=self_color,
            frame=frame,
            mol_index=mol_index,
            conf_id=np.ascontiguousarray(self.conf_id[sel]),
            degenerate_axes=degenerate,
            _gpu=gpu,
            molecule_names=names,
        )

    @classmethod
    def concat(cls, sets: Sequence[ShapeSet], *, reindex_molecules: bool = True) -> ShapeSet:
        """Concatenate non-empty ShapeSets into a single GPU-resident ShapeSet."""
        set_list = list(sets)
        if not set_list:
            raise ValueError("need at least one ShapeSet to concatenate")
        if len(set_list) == 1:
            return set_list[0]

        max_u32 = np.iinfo(np.uint32).max
        if sum(len(s.atoms) for s in set_list) > max_u32:
            raise ValueError("concatenated atom count exceeds uint32 range")
        if sum(len(s.features) for s in set_list) > max_u32:
            raise ValueError("concatenated feature count exceeds uint32 range")

        atoms = np.concatenate([s.atoms for s in set_list])
        features = np.concatenate([s.features for s in set_list])
        atom_counts = np.concatenate([np.diff(s.offsets.astype(np.uint64)) for s in set_list])
        offsets = np.concatenate([[0], np.cumsum(atom_counts, dtype=np.uint64)]).astype(np.uint32)
        feat_counts = np.concatenate(
            [np.diff(s.feature_offsets.astype(np.uint64)) for s in set_list]
        )
        feature_offsets = np.concatenate([[0], np.cumsum(feat_counts, dtype=np.uint64)]).astype(
            np.uint32
        )

        mol_shifts = [0] * len(set_list)
        if reindex_molecules:
            i32_min = np.iinfo(np.int32).min
            i32_max = np.iinfo(np.int32).max
            mol_parts = [set_list[0].mol_index]
            next_mol = int(set_list[0].mol_index.max()) + 1
            for i, s in enumerate(set_list[1:], start=1):
                s_min = int(s.mol_index.min())
                s_max = int(s.mol_index.max())
                delta = next_mol - s_min
                if s_min + delta < i32_min or s_max + delta > i32_max:
                    raise ValueError("reindexed mol_index exceeds int32 range")
                shifted = (s.mol_index.astype(np.int64) + delta).astype(np.int32)
                mol_parts.append(shifted)
                mol_shifts[i] = delta
                next_mol = s_max + delta + 1
            mol_index = np.concatenate(mol_parts)
        else:
            mol_index = np.concatenate([s.mol_index for s in set_list])

        names = {}
        for s, shift in zip(set_list, mol_shifts):
            for index, name in s.molecule_names.items():
                shifted_index = index + shift
                if names.setdefault(shifted_index, name) != name:
                    raise ValueError(f"conflicting names for mol_index {shifted_index}")

        self_overlap = np.concatenate([s.self_overlap for s in set_list])
        self_color = np.concatenate([s.self_color for s in set_list])
        frame = np.concatenate([s.frame for s in set_list])
        degenerate = np.concatenate([s.degenerate_axes for s in set_list])
        gpu = _core.Shapes(
            atoms,
            offsets,
            features,
            feature_offsets,
            frame,
            degenerate,
            self_overlap,
            self_color,
        )
        return cls(
            atoms=atoms,
            offsets=offsets,
            self_overlap=self_overlap,
            features=features,
            feature_offsets=feature_offsets,
            self_color=self_color,
            frame=frame,
            mol_index=mol_index,
            conf_id=np.concatenate([s.conf_id for s in set_list]),
            degenerate_axes=degenerate,
            _gpu=gpu,
            molecule_names=names,
        )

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
        molecule_names: Mapping[int, str] | None = None,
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
        gpu = _core.Shapes(atoms, atom_offsets, features, feat_offsets, frames, degenerate)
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
            molecule_names={} if molecule_names is None else molecule_names,
        )

    @classmethod
    def _from_packed(cls, packed: tuple | None) -> ShapeSet:
        if packed is None:
            raise ValueError("no conformers to read")
        (
            all_coords,
            all_radii,
            offsets,
            all_feat_coords,
            all_feat_types,
            feat_offsets,
            mol_index,
            conf_id,
            molecule_names,
        ) = packed
        return cls.from_arrays(
            all_coords,
            all_radii,
            offsets,
            feature_coords=all_feat_coords,
            feature_types=all_feat_types,
            feature_offsets=feat_offsets,
            mol_index=mol_index,
            conf_id=conf_id,
            molecule_names=molecule_names,
        )

    @classmethod
    def from_rdkit(
        cls,
        mols: Iterable,
        conf_ids: Sequence[int | Iterable[int]] | None = None,
        color: bool = True,
        *,
        workers: int = 1,
        skip_invalid: bool = False,
    ) -> ShapeSet:
        """Read the heavy atoms and color features of RDKit molecules.

        ``conf_ids[i]`` is one conformer id or several for ``mols[i]``. With no
        ``conf_ids``, every conformer of every molecule is read. With
        ``color=False``, no color features are read, as with RDKit
        ``ShapeInputOptions.useColors = False``. Nonempty RDKit ``_Name`` values
        are stored in ``molecule_names``.
        """
        return cls._from_packed(
            extract_rdkit_packed(mols, conf_ids, color, workers, skip_invalid)
        )

    @classmethod
    def iter_rdkit(
        cls,
        mols: Iterable,
        *,
        batch_size: int = 4096,
        color: bool = True,
        skip_invalid: bool = False,
        workers: int = 1,
    ) -> Iterator[ShapeSet]:
        """Stream RDKit molecules into ``ShapeSet`` batches targeting ``batch_size`` conformers per batch while keeping each molecule's conformers together."""
        for packed in iter_rdkit_packed(mols, batch_size, color, skip_invalid, workers):
            yield cls._from_packed(packed)

    @classmethod
    def iter_sdf(
        cls,
        path: str | os.PathLike[str],
        *,
        batch_size: int = 4096,
        color: bool = True,
        sanitize: bool = True,
        remove_hs: bool = False,
        skip_invalid: bool = False,
        workers: int = 1,
    ) -> Iterator[ShapeSet]:
        """Stream an ``.sdf`` or ``.sdf.gz`` file into ``ShapeSet`` batches."""
        for packed in iter_sdf_packed(
            path, batch_size, color, sanitize, remove_hs, skip_invalid, workers
        ):
            yield cls._from_packed(packed)

    @classmethod
    def from_sdf(
        cls,
        path: str | os.PathLike[str],
        *,
        color: bool = True,
        sanitize: bool = True,
        remove_hs: bool = False,
        skip_invalid: bool = False,
        workers: int = 1,
    ) -> ShapeSet:
        """Read an ``.sdf`` or ``.sdf.gz`` file into a single GPU-resident ``ShapeSet``."""
        return cls._from_packed(
            extract_sdf_packed(path, color, sanitize, remove_hs, skip_invalid, workers)
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write an aligned binary file atomically. Use a .npz suffix for the legacy archive."""
        arrays = {name: getattr(self, name) for name in REQUIRED_ARRAYS}
        if self.molecule_names:
            arrays["molecule_names"] = encode_names(self.molecule_names)
        save_archive(Path(path), arrays)

    @classmethod
    def load(cls, path: str | os.PathLike[str], *, mmap: bool = False) -> ShapeSet:
        """Load a ShapeSet and make its conformers available to Metal.

        With ``mmap=True``, host arrays in an aligned file are read-only views of
        the file. Metal can bind the mapped atom, feature, and offset sections
        directly. Replace mapped files atomically.
        """
        with Path(path).open("rb") as f:
            return cls._load_file(f, mmap=mmap)

    @classmethod
    def _load_file(cls, f: BinaryIO, *, mmap: bool) -> ShapeSet:
        archive, mapped_sections = load_archive(f, mmap=mmap)
        missing = REQUIRED_ARRAYS - archive.keys()
        if missing:
            raise ValueError(f"ShapeSet archive missing fields: {sorted(missing)}")

        atoms = _checked_archive_array(archive["atoms"], "atoms", np.float32, (4,))
        if not np.all((atoms[:, 3] >= 1e-12) & (atoms[:, 3] <= 1e12)):
            raise ValueError("invalid atom alpha values in ShapeSet archive")
        features = _checked_archive_array(archive["features"], "features", np.float32, (4,))
        offsets = _as_uint32_offsets(
            archive["offsets"], "offsets", None, len(atoms), strictly_increasing=True, copy=False
        )
        n_confs = len(offsets) - 1
        feature_offsets = _as_uint32_offsets(
            archive["feature_offsets"], "feature_offsets", n_confs + 1, len(features),
            strictly_increasing=False, copy=False,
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
        frame = _checked_archive_array(archive["frame"], "frame", np.float32, (4, 4), n_confs)
        mol_index = _checked_archive_array(
            archive["mol_index"], "mol_index", np.int32, length=n_confs
        )
        conf_id = _checked_archive_array(archive["conf_id"], "conf_id", np.int32, length=n_confs)
        degenerate_axes = _checked_archive_array(
            archive["degenerate_axes"], "degenerate_axes", np.bool_, length=n_confs
        )
        names = decode_names(archive["molecule_names"]) if "molecule_names" in archive else {}

        mapped_inputs = (
            (f.fileno(), mapped_sections["atoms"], mapped_sections["offsets"],
             mapped_sections["features"], mapped_sections["feature_offsets"])
            if mapped_sections else None
        )
        gpu = _core.Shapes(
            atoms,
            offsets,
            features,
            feature_offsets,
            frame,
            degenerate_axes,
            self_overlap,
            self_color,
            mapped_inputs,
        )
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
            molecule_names=names,
        )


def _as_float64_array(
    value: np.ndarray,
    name: str,
    *,
    ndim: int | None = None,
    ncols: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must be a real numeric array")
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if ndim is not None and (arr.ndim != ndim or (ncols is not None and arr.shape[1] != ncols)):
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
    copy: bool = True,
) -> np.ndarray:
    arr = _as_int_array(value, name)
    snap = arr.copy() if copy else arr
    if len(snap) < 2 or (expected_len is not None and len(snap) != expected_len):
        raise ValueError(f"{name} has invalid length {len(snap)}")
    if snap.min() < 0 or snap.max() > np.iinfo(np.uint32).max:
        raise ValueError(f"{name} values out of uint32 range")
    out = np.ascontiguousarray(snap, dtype=np.uint32)
    if int(out[0]) != 0 or int(out[-1]) != expected_end:
        raise ValueError(f"{name} must start at 0 and end at {expected_end}")
    if strictly_increasing:
        ok = np.all(out[1:] > out[:-1])
    else:
        ok = np.all(out[1:] >= out[:-1])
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
    if dtype is np.bool_ and np.any(out.view(np.uint8) > 1):
        raise ValueError(f"archive field {name} contains invalid boolean bytes")
    return out
