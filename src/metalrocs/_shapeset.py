from __future__ import annotations

import os
import stat
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO, TYPE_CHECKING, Literal

import numpy as np

from metalrocs import _core
from metalrocs._color import COLOR_RADIUS, ColorForceField, MAX_FEATURE_TYPE, _alphas
from metalrocs._rdkit_io import (
    BONDI_RADII,
    extract_rdkit_packed,
    extract_sdf_packed,
    iter_rdkit_packed,
    iter_sdf_packed,
)

from metalrocs._shapeset_io import REQUIRED_ARRAYS, decode_names, encode_names, load_archive, save_archive

if TYPE_CHECKING:
    from rdkit.Chem.rdShapeAlign import ShapeInputOptions

_Gaussian = Literal["pubchem", "exact"]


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
    gaussian: _Gaussian = "pubchem"
    force_field: ColorForceField | None = None
    atom_weights: np.ndarray | None = None
    feature_weights: np.ndarray | None = None
    feature_radii: np.ndarray | None = None
    _record_index: np.ndarray | None = field(default=None, repr=False)
    _source_token: object | None = field(default=None, repr=False)
    _input_coords: np.ndarray | None = field(default=None, repr=False)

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

        for values in (self.atom_weights, self.feature_weights, self.feature_radii, self._input_coords):
            if values is not None:
                values.flags.writeable = False
        if self._record_index is not None:
            if (
                not isinstance(self._record_index, np.ndarray)
                or self._record_index.ndim != 1
                or self._record_index.dtype != np.int64
                or len(self._record_index) != len(self)
                or np.any(self._record_index < -1)
            ):
                raise ValueError("record_index must be a 1D int64 array with values >= -1")
            self._record_index.flags.writeable = False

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
        atom_weights = _select_values(self.atom_weights, self.offsets, sel)
        feature_weights = _select_values(self.feature_weights, self.feature_offsets, sel)
        feature_radii = _select_values(self.feature_radii, self.feature_offsets, sel)
        gpu = _core.Shapes(
            atoms,
            offsets,
            features,
            feature_offsets,
            frame,
            degenerate,
            self_overlap,
            self_color,
            exact=self.gaussian == "exact",
            atom_weights=atom_weights,
            **_color_gpu(self.force_field, feature_weights, feature_radii, len(features)),
        )
        preserved_coords = (
            self._input_coords
            if self._input_coords is not None
            and len(self) == 1
            and (
                (isinstance(sel, slice) and sel == slice(0, 1))
                or (not isinstance(sel, slice) and len(sel) == 1 and int(sel[0]) == 0)
            )
            else None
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
            gaussian=self.gaussian,
            force_field=self.force_field,
            atom_weights=atom_weights,
            feature_weights=feature_weights,
            feature_radii=feature_radii,
            _record_index=(
                None if self._record_index is None else np.ascontiguousarray(self._record_index[sel], dtype=np.int64)
            ),
            _source_token=self._source_token,
            _input_coords=preserved_coords,
        )

    @classmethod
    def concat(cls, sets: Sequence[ShapeSet], *, reindex_molecules: bool = True) -> ShapeSet:
        """Concatenate non-empty ShapeSets into a single GPU-resident ShapeSet."""
        set_list = list(sets)
        if not set_list:
            raise ValueError("need at least one ShapeSet to concatenate")
        if len(set_list) == 1:
            return set_list[0]

        gaussian = set_list[0].gaussian
        if any(s.gaussian != gaussian for s in set_list):
            raise ValueError("Gaussian modes must match")

        force_field = set_list[0].force_field
        if any(s.force_field != force_field for s in set_list):
            raise ValueError("color force fields must match")

        max_u32 = np.iinfo(np.uint32).max
        if sum(len(s.atoms) for s in set_list) > max_u32:
            raise ValueError("concatenated atom count exceeds uint32 range")
        if sum(len(s.features) for s in set_list) > max_u32:
            raise ValueError("concatenated feature count exceeds uint32 range")

        atoms = np.concatenate([s.atoms for s in set_list])
        features = np.concatenate([s.features for s in set_list])
        atom_weights = _concat_weights(set_list, "atom_weights", "atoms")
        feature_weights = _concat_weights(set_list, "feature_weights", "features")
        feature_radii = None
        if any(s.feature_radii is not None for s in set_list):
            default_radii = np.array(
                [0.0, *(force_field.radii if force_field else [COLOR_RADIUS] * MAX_FEATURE_TYPE)],
                dtype=np.float32,
            )
            feature_radii = np.concatenate([
                s.feature_radii if s.feature_radii is not None else default_radii[s.features[:, 3].astype(int)]
                for s in set_list
            ])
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
        first_token = set_list[0]._source_token
        same_source = first_token is not None and all(s._source_token == first_token for s in set_list)
        has_grouped = any(s._record_index is not None for s in set_list)
        record_index = None
        source_token: object | None = None
        if has_grouped:
            if same_source:
                record_index = np.ascontiguousarray(
                    np.concatenate([
                        s._record_index if s._record_index is not None else s.mol_index.astype(np.int64)
                        for s in set_list
                    ]),
                    dtype=np.int64,
                )
                source_token = first_token
            else:
                record_index = np.full(len(self_overlap), -1, dtype=np.int64)
        elif same_source and all(shift == 0 for shift in mol_shifts):
            source_token = first_token
        gpu = _core.Shapes(
            atoms,
            offsets,
            features,
            feature_offsets,
            frame,
            degenerate,
            self_overlap,
            self_color,
            exact=gaussian == "exact",
            atom_weights=atom_weights,
            **_color_gpu(force_field, feature_weights, feature_radii, len(features)),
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
            gaussian=gaussian,
            force_field=force_field,
            atom_weights=atom_weights,
            feature_weights=feature_weights,
            feature_radii=feature_radii,
            _record_index=record_index,
            _source_token=source_token,
        )

    @classmethod
    def from_arrays(
        cls,
        coords: np.ndarray,
        radii: np.ndarray,
        offsets: np.ndarray | None = None,
        *,
        atom_weights: np.ndarray | None = None,
        feature_coords: np.ndarray | None = None,
        feature_types: np.ndarray | None = None,
        feature_offsets: np.ndarray | None = None,
        feature_weights: np.ndarray | None = None,
        feature_radii: np.ndarray | None = None,
        force_field: ColorForceField | None = None,
        mol_index: np.ndarray | None = None,
        conf_id: np.ndarray | None = None,
        molecule_names: Mapping[int, str] | None = None,
        gaussian: _Gaussian = "pubchem",
    ) -> ShapeSet:
        """Build a GPU-resident ShapeSet from raw coordinates, atom radii, and optional features."""
        if force_field is not None and not isinstance(force_field, ColorForceField):
            raise TypeError("force_field must be a ColorForceField")
        if gaussian not in ("pubchem", "exact"):
            raise ValueError("gaussian must be pubchem or exact")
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
        alpha_arr = _alphas(radii_arr, "radii")

        if offsets is None:
            atom_offsets = np.array([0, n_atoms], dtype=np.uint32)
        else:
            atom_offsets = _as_uint32_offsets(
                offsets, "offsets", None, n_atoms, strictly_increasing=True
            )
        n_confs = len(atom_offsets) - 1

        if feature_coords is None:
            if any(v is not None for v in (feature_types, feature_offsets, feature_weights, feature_radii)):
                raise ValueError(
                    "feature types, offsets, weights, and radii require feature_coords"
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
            max_type = MAX_FEATURE_TYPE if force_field is None else len(force_field.names)
            if n_features and (raw_types.min() < 1 or raw_types.max() > max_type):
                raise ValueError(f"feature_types values must be in [1, {max_type}]")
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

        atom_weights = _optional_float32(atom_weights, "atom_weights", n_atoms)
        if atom_weights is not None and np.any(atom_weights < 0):
            raise ValueError("atom_weights must be nonnegative")
        feature_weights = _optional_float32(feature_weights, "feature_weights", len(feat_coords_arr))
        feature_radii = _optional_float32(feature_radii, "feature_radii", len(feat_coords_arr))
        atoms, features, frames, degenerate = _core.prepare_conformers(
            coords_arr, alpha_arr, atom_offsets, feat_coords_arr, feat_types_arr, feat_offsets
        )
        gpu = _core.Shapes(
            atoms, atom_offsets, features, feat_offsets, frames, degenerate,
            exact=gaussian == "exact",
            atom_weights=atom_weights,
            **_color_gpu(force_field, feature_weights, feature_radii, len(features)),
        )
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
            gaussian=gaussian,
            force_field=force_field,
            atom_weights=atom_weights,
            feature_weights=feature_weights,
            feature_radii=feature_radii,
            _input_coords=coords_arr.copy() if n_confs == 1 else None,
        )

    @classmethod
    def _from_packed(cls, packed: tuple | None, gaussian: _Gaussian, force_field: ColorForceField | None = None) -> ShapeSet:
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
            feature_radii,
            record_index,
        ) = packed
        shapes = cls.from_arrays(
            all_coords,
            all_radii,
            offsets,
            feature_coords=all_feat_coords,
            feature_types=all_feat_types,
            feature_offsets=feat_offsets,
            feature_radii=feature_radii,
            mol_index=mol_index,
            conf_id=conf_id,
            molecule_names=molecule_names,
            gaussian=gaussian,
            force_field=force_field,
        )
        if record_index is None:
            return shapes
        return replace(shapes, _record_index=np.ascontiguousarray(record_index, dtype=np.int64))

    @classmethod
    def from_rdkit(
        cls,
        mols: Iterable,
        conf_ids: Sequence[int | Iterable[int]] | None = None,
        color: bool = True,
        *,
        workers: int = 1,
        gaussian: _Gaussian = "pubchem",
        force_field: ColorForceField | None = None,
        shape_options: ShapeInputOptions | Sequence[ShapeInputOptions | None] | None = None,
        skip_invalid: bool = False,
    ) -> ShapeSet:
        """Read the heavy atoms and color features of RDKit molecules.

        ``conf_ids[i]`` is one conformer id or several for ``mols[i]``. With no
        ``conf_ids``, every conformer of every molecule is read. With
        ``color=False``, no color features are read, as with RDKit
        ``ShapeInputOptions.useColors = False``. Nonempty RDKit ``_Name`` values
        are stored in ``molecule_names``.
        Supply ``shape_options`` once for the input or once per molecule. Custom
        feature positions use input coordinates. The prepared shape has its own
        inertial frame regardless of the RDKit ``normalize`` setting.
        """
        return cls._from_packed(
            extract_rdkit_packed(mols, conf_ids, color, workers, skip_invalid, force_field, shape_options),
            gaussian, force_field,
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
        gaussian: _Gaussian = "pubchem",
        force_field: ColorForceField | None = None,
        shape_options: ShapeInputOptions | None = None,
    ) -> Iterator[ShapeSet]:
        """Stream RDKit molecules into ``ShapeSet`` batches targeting ``batch_size`` conformers per batch while keeping each molecule's conformers together."""
        for packed in iter_rdkit_packed(mols, batch_size, color, skip_invalid, workers, force_field, shape_options):
            yield cls._from_packed(packed, gaussian, force_field)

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
        gaussian: _Gaussian = "pubchem",
        force_field: ColorForceField | None = None,
        shape_options: ShapeInputOptions | None = None,
        group_by: str | None = None,
    ) -> Iterator[ShapeSet]:
        """Stream an ``.sdf`` or ``.sdf.gz`` file into ``ShapeSet`` batches.

        When ``group_by`` is set, consecutive records sharing the same key are
        coalesced into one molecule while retaining original SDF record indices,
        and nonconsecutive repeated keys raise ``ValueError``.
        """
        source_info: dict[str, object] = {}
        for packed in iter_sdf_packed(
            path, batch_size, color, sanitize, remove_hs, skip_invalid, workers,
            force_field, shape_options, group_by, source_info=source_info,
        ):
            yield replace(
                cls._from_packed(packed, gaussian, force_field),
                _source_token=source_info.get("token"),
            )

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
        gaussian: _Gaussian = "pubchem",
        force_field: ColorForceField | None = None,
        shape_options: ShapeInputOptions | None = None,
        group_by: str | None = None,
    ) -> ShapeSet:
        """Read an ``.sdf`` or ``.sdf.gz`` file into a single GPU-resident ``ShapeSet``.

        When ``group_by`` is set, records sharing ``_Name`` or the named SD
        property are assigned the same ``mol_index`` and sequential ``conf_id``
        values while retaining original SDF record indices for aligned export.
        """
        source_info: dict[str, object] = {}
        shapes = cls._from_packed(
            extract_sdf_packed(
                path, color, sanitize, remove_hs, skip_invalid, workers,
                force_field, shape_options, group_by, source_info=source_info,
            ),
            gaussian, force_field,
        )
        return replace(shapes, _source_token=source_info.get("token"))

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write an aligned binary file atomically. Use a .npz suffix for the legacy archive."""
        save_archive(Path(path), self._archive_arrays())

    def _archive_arrays(self) -> dict[str, np.ndarray]:
        arrays = {name: getattr(self, name) for name in REQUIRED_ARRAYS}
        if self.molecule_names:
            arrays["molecule_names"] = encode_names(self.molecule_names)
        if self.gaussian == "exact":
            arrays["gaussian"] = np.array([1], dtype=np.uint8)
        if self.force_field is not None:
            arrays["force_field"] = self.force_field._encode()
        for name in ("atom_weights", "feature_weights", "feature_radii"):
            value = getattr(self, name)
            if value is not None:
                arrays[name] = value
        if self._record_index is not None:
            arrays["record_index"] = self._record_index
        if isinstance(self._source_token, tuple) and self._source_token[0] == "sdf":
            arrays["source_id"] = np.frombuffer(self._source_token[1], dtype=np.uint8)
        return arrays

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
        if "exclusions" in archive:
            raise ValueError("archive holds a ShapeQuery. Load it with ShapeQuery.load")
        return cls._from_archive(archive, f, mapped_sections)

    @classmethod
    def _from_archive(
        cls, archive: dict[str, np.ndarray], f: BinaryIO, mapped_sections: dict[str, int],
    ) -> ShapeSet:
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
        gaussian: _Gaussian = "pubchem"
        if "gaussian" in archive:
            mode = _checked_archive_array(archive["gaussian"], "gaussian", np.uint8, length=1)
            if mode[0] != 1:
                raise ValueError("unknown archive Gaussian mode")
            gaussian = "exact"

        force_field = ColorForceField._decode(archive["force_field"]) if "force_field" in archive else None
        if force_field is not None and np.any(features[:, 3] > len(force_field.names)):
            raise ValueError("archive feature type exceeds its color force field")
        atom_weights = _archive_optional(archive, "atom_weights", len(atoms))
        if atom_weights is not None and np.any(atom_weights < 0):
            raise ValueError("archive atom_weights must be nonnegative")
        feature_weights = _archive_optional(archive, "feature_weights", len(features))
        feature_radii = _archive_optional(archive, "feature_radii", len(features))
        record_index = (
            _checked_archive_array(archive["record_index"], "record_index", np.int64, length=n_confs)
            if "record_index" in archive
            else None
        )
        source_token: object = _archive_source_token(f)
        if "source_id" in archive:
            source_id = _checked_archive_array(archive["source_id"], "source_id", np.uint8, length=16)
            source_token = ("sdf", source_id.tobytes())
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
            exact=gaussian == "exact",
            atom_weights=atom_weights,
            mapped_inputs=mapped_inputs,
            **_color_gpu(force_field, feature_weights, feature_radii, len(features)),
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
            gaussian=gaussian,
            force_field=force_field,
            atom_weights=atom_weights,
            feature_weights=feature_weights,
            feature_radii=feature_radii,
            _record_index=record_index,
            _source_token=source_token,
        )


def _archive_source_token(f: BinaryIO) -> tuple:
    try:
        st = os.fstat(f.fileno())
    except (AttributeError, OSError, ValueError):
        return ("archive", object())
    if not stat.S_ISREG(st.st_mode) or st.st_nlink == 0:
        return ("archive", object())
    return ("archive", st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _concat_weights(sets: Sequence[ShapeSet], field: str, points: str) -> np.ndarray | None:
    if all(getattr(s, field) is None for s in sets):
        return None
    parts = []
    for shapes in sets:
        values = getattr(shapes, field)
        parts.append(np.ones(len(getattr(shapes, points)), np.float32) if values is None else values)
    return np.concatenate(parts)


def _select_values(values: np.ndarray | None, offsets: np.ndarray, sel: slice | np.ndarray):
    if values is None:
        return None
    if isinstance(sel, slice):
        return values[offsets[sel.start]:offsets[sel.stop]]
    return np.concatenate([values[offsets[i]:offsets[i + 1]] for i in sel])


def _optional_float32(value, name: str, length: int) -> np.ndarray | None:
    if value is None:
        return None
    data = _as_float64_array(value, name, shape=(length,))
    with np.errstate(over="ignore"):
        out = data.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must fit in float32")
    return out


def _archive_optional(archive: dict, key: str, length: int) -> np.ndarray | None:
    if key not in archive:
        return None
    return _checked_archive_array(archive[key], key, np.float32, length=length)


def _color_gpu(force_field, weights, radii, n_features: int) -> dict:
    options = {}
    if force_field is not None:
        options["color_model"] = force_field._gpu_parameters()
        options["ring_type"] = force_field.type_id("ring") if "ring" in force_field.names else 0
    if weights is not None or radii is not None:
        if weights is not None and np.any(weights < 0):
            raise ValueError("feature_weights must be nonnegative")
        feature_params = np.empty((n_features, 2), dtype=np.float32)
        feature_params[:, 0] = 1.0 if weights is None else weights
        feature_params[:, 1] = 0.0 if radii is None else _alphas(radii, "feature_radii")
        options["feature_params"] = feature_params
    return options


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
