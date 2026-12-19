from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from operator import index
from os import PathLike
from pathlib import Path
from typing import BinaryIO

import numpy as np

from moloverlay import _core
from moloverlay._color import COLOR_RADIUS, KAPPA, MAX_FEATURE_TYPE, _alphas
from moloverlay._shapeset import ShapeSet, _as_float64_array, _checked_archive_array, _color_gpu
from moloverlay._shapeset_io import load_archive, save_archive


@dataclass(frozen=True, eq=False)
class ShapeQuery:
    """One query shape with an editable pharmacophore and optional pocket exclusions.

    Positions for new features and exclusions use the shape's input coordinates.
    Each row in ``exclusions`` is ``x, y, z, radius, weight``. Weights are
    nonnegative magnitudes of the Gaussian penalties.
    """

    shape: ShapeSet
    exclusions: np.ndarray | None = None
    _gpu_exclusions: np.ndarray | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        if not isinstance(self.shape, ShapeSet) or len(self.shape) != 1:
            raise ValueError("ShapeQuery requires a ShapeSet with one conformer")
        if self.exclusions is None:
            return
        rows = _as_float64_array(self.exclusions, "exclusions", ndim=2, ncols=5).copy()
        if np.any(rows[:, 4] < 0):
            raise ValueError("exclusion weights must be nonnegative")
        with np.errstate(over="ignore"):
            packed = np.zeros((len(rows), 8), dtype=np.float32)
            packed[:, :3] = _inertial_points(rows[:, :3], self.shape)
            packed[:, 3] = _alphas(rows[:, 3], "exclusion radii")
            packed[:, 4] = rows[:, 4]
        if not np.isfinite(packed).all():
            raise ValueError("exclusions must fit in float32 in the query frame")
        rows.flags.writeable = False
        packed.flags.writeable = False
        object.__setattr__(self, "exclusions", rows)
        object.__setattr__(self, "_gpu_exclusions", packed if len(packed) else None)

    @classmethod
    def from_consensus(
        cls, ligands: Iterable[ShapeSet], *, weights: Sequence[float] | None = None
    ) -> ShapeQuery:
        """Average the Gaussian densities of pre-aligned single-conformer ligands."""
        shapes = list(ligands)
        if not shapes or any(len(shape) != 1 for shape in shapes):
            raise ValueError("consensus requires at least one single-conformer ligand")
        model, gaussian = shapes[0].force_field, shapes[0].gaussian
        if any(s.force_field != model or s.gaussian != gaussian for s in shapes):
            raise ValueError("consensus ligands must share a color force field and Gaussian mode")
        w = np.ones(len(shapes)) if weights is None else _as_float64_array(weights, "weights", shape=(len(shapes),))
        total = w.sum()
        if np.any(w < 0) or not np.isfinite(total) or total <= 0:
            raise ValueError("consensus weights must be nonnegative with a positive finite sum")
        w = w / total
        included = [(s, weight) for s, weight in zip(shapes, w) if weight > 0]
        use_radii = any(s.feature_radii is not None for s, _ in included)
        return cls(ShapeSet.from_arrays(
            np.concatenate([_input_points(s.atoms, s) for s, _ in included]),
            np.sqrt(KAPPA / np.concatenate([s.atoms[:, 3].astype(np.float64) for s, _ in included])),
            atom_weights=np.concatenate([weight * _weights(s.atom_weights, len(s.atoms)) for s, weight in included]),
            feature_coords=np.concatenate([_input_points(s.features, s) for s, _ in included]),
            feature_types=np.concatenate([s.features[:, 3].astype(np.int32) for s, _ in included]),
            feature_weights=np.concatenate([
                weight * _weights(s.feature_weights, len(s.features)) for s, weight in included
            ]),
            feature_radii=np.concatenate([_feature_radii(s) for s, _ in included]) if use_radii else None,
            force_field=model,
            gaussian=gaussian,
        ))

    def with_feature_weight(self, feature_index: int, weight: float) -> ShapeQuery:
        """Return a query with the new weight. Use zero to disable a feature."""
        weights = _weights(self.shape.feature_weights, len(self.shape.features)).copy()
        weights[index(feature_index)] = _checked_weight(weight)
        return self._with_features(self.shape.features, weights, self.shape.feature_radii)

    def add_feature(
        self, position: Sequence[float], feature_type: int | str, *,
        weight: float = 1.0, radius: float | None = None,
    ) -> ShapeQuery:
        """Append a Gaussian feature to the query's pharmacophore."""
        model = self.shape.force_field
        names = _default_feature_names() if model is None else model.names
        if isinstance(feature_type, str):
            feature_type = names.index(feature_type) + 1
        kind = index(feature_type)
        max_type = MAX_FEATURE_TYPE if model is None else len(names)
        if not 1 <= kind <= max_type:
            raise ValueError(f"feature_type must be in [1, {max_type}]")
        xyz = _as_float64_array(position, "position", shape=(3,))
        with np.errstate(over="ignore"):
            row = np.append(_inertial_points(xyz, self.shape), kind).astype(np.float32)
        if not np.isfinite(row).all():
            raise ValueError("feature position must fit in float32 in the query frame")
        weights = np.append(_weights(self.shape.feature_weights, len(self.shape.features)), _checked_weight(weight))
        radii = None
        if self.shape.feature_radii is not None or radius is not None:
            default = COLOR_RADIUS if model is None else model.radii[kind - 1]
            radii = np.append(_feature_radii(self.shape), default if radius is None else radius).astype(np.float32)
        return self._with_features(np.vstack([self.shape.features, row]), weights, radii)

    def with_exclusions(
        self, coords: np.ndarray, radii: np.ndarray, *, weights: np.ndarray | None = None,
    ) -> ShapeQuery:
        """Replace the pocket exclusions with the supplied receptor atom Gaussians."""
        xyz = _as_float64_array(coords, "coords", ndim=2, ncols=3)
        r = _as_float64_array(radii, "radii", shape=(len(xyz),))
        w = np.ones(len(xyz)) if weights is None else _as_float64_array(weights, "weights", shape=(len(xyz),))
        return replace(self, exclusions=np.column_stack([xyz, r, w]))

    def with_receptor(
        self,
        receptor,
        *,
        cutoff: float | None = 6.0,
        weight: float = 1.0,
        conf_id: int = -1,
    ) -> ShapeQuery:
        """Replace pocket exclusions with heavy atoms from an RDKit receptor molecule."""
        from moloverlay._rdkit_io import extract_receptor_exclusions

        if isinstance(weight, (bool, np.bool_)):
            raise ValueError("weight must be nonnegative and fit in float32")
        checked_weight = float(_checked_weight(weight))
        if cutoff is None:
            effective_cutoff: float | None = None
        else:
            if isinstance(cutoff, (bool, np.bool_)):
                raise ValueError("cutoff must be a positive finite number or None")
            try:
                cutoff_val = float(cutoff)
            except OverflowError as exc:
                raise ValueError("cutoff must be a positive finite number or None") from exc
            if not np.isfinite(cutoff_val) or cutoff_val <= 0.0:
                raise ValueError("cutoff must be a positive finite number or None")
            if self.shape._input_coords is not None:
                effective_cutoff = cutoff_val
            else:
                with np.errstate(over="ignore"):
                    effective_cutoff = cutoff_val + _reconstruction_tolerance(self.shape)
                if not np.isfinite(effective_cutoff):
                    effective_cutoff = float(np.finfo(np.float64).max)
        query_coords = (
            self.shape._input_coords
            if self.shape._input_coords is not None
            else _input_points(self.shape.atoms, self.shape)
        )
        coords, radii = extract_receptor_exclusions(
            receptor, query_coords, cutoff=effective_cutoff, conf_id=conf_id
        )
        if len(coords) == 0:
            return replace(self, exclusions=None)
        return self.with_exclusions(
            coords, radii, weights=np.full(len(coords), checked_weight, dtype=np.float64)
        )

    def _with_features(self, features: np.ndarray, weights: np.ndarray, radii: np.ndarray | None) -> ShapeQuery:
        shape = self.shape
        offsets = np.array([0, len(features)], dtype=np.uint32)
        gpu = _core.Shapes(
            shape.atoms, shape.offsets, features, offsets, shape.frame, shape.degenerate_axes,
            shape.self_overlap, exact=shape.gaussian == "exact", atom_weights=shape.atom_weights,
            **_color_gpu(shape.force_field, weights, radii, len(features)),
        )
        return replace(self, shape=replace(
            shape, features=features, feature_offsets=offsets, self_color=gpu.self_color(),
            feature_weights=weights, feature_radii=radii, _gpu=gpu,
        ))

    def save(self, path: str | PathLike[str]) -> None:
        """Write the query, feature edits, and pocket exclusions atomically."""
        arrays = self.shape._archive_arrays()
        arrays["exclusions"] = np.empty((0, 5)) if self.exclusions is None else self.exclusions
        save_archive(Path(path), arrays)

    @classmethod
    def load(cls, path: str | PathLike[str], *, mmap: bool = False) -> ShapeQuery:
        """Load a query saved by ``ShapeQuery.save``."""
        with Path(path).open("rb") as f:
            return cls._load_file(f, mmap=mmap)

    @classmethod
    def _load_file(cls, f: BinaryIO, *, mmap: bool = False) -> ShapeQuery:
        arrays, mapped_sections = load_archive(f, mmap=mmap)
        return cls._from_archive(arrays, f, mapped_sections)

    @classmethod
    def _from_archive(
        cls, arrays: dict[str, np.ndarray], f: BinaryIO, mapped_sections: dict[str, int],
    ) -> ShapeQuery:
        if "exclusions" not in arrays:
            raise ValueError("archive holds a ShapeSet. Load it with ShapeSet.load")
        exclusions = _checked_archive_array(arrays.pop("exclusions"), "exclusions", np.float64, (5,))
        shape = ShapeSet._from_archive(arrays, f, mapped_sections)
        return cls(shape, exclusions if len(exclusions) else None)


def _input_points(points: np.ndarray, shape: ShapeSet) -> np.ndarray:
    frame = shape.frame[0].astype(np.float64)
    return points[:, :3] @ frame[:3, :3].T + frame[:3, 3]


def _inertial_points(points: np.ndarray, shape: ShapeSet) -> np.ndarray:
    frame = shape.frame[0].astype(np.float64)
    return (points - frame[:3, 3]) @ frame[:3, :3]


def _f32_half_ulp(values: np.ndarray) -> np.ndarray:
    mag = np.abs(values)
    _, exp = np.frexp(mag)
    ulp = np.ldexp(1.0, np.maximum(exp.astype(np.int32) - 24, -149))
    return np.where(mag > 0, 0.5 * ulp, 0.0)


def _reconstruction_tolerance(shape: ShapeSet) -> float:
    atoms = shape.atoms[:, :3]
    rot = shape.frame[0, :3, :3]
    trans = shape.frame[0, :3, 3]
    da = np.linalg.norm(_f32_half_ulp(atoms), axis=1)
    drot = _f32_half_ulp(rot)
    dra = np.linalg.norm(np.abs(atoms.astype(np.float64)) @ drot.T, axis=1)
    dt = float(np.linalg.norm(_f32_half_ulp(trans)))
    return float(np.max(da + dra) + dt) * 1.05


def _default_feature_names() -> tuple[str, ...]:
    from moloverlay._rdkit_io import FEATURE_SMARTS

    return tuple(FEATURE_SMARTS)


def _feature_radii(shape: ShapeSet) -> np.ndarray:
    if shape.feature_radii is not None:
        return shape.feature_radii
    if shape.force_field is None:
        return np.full(len(shape.features), COLOR_RADIUS, np.float32)
    return np.asarray(shape.force_field.radii, dtype=np.float32)[shape.features[:, 3].astype(int) - 1]


def _weights(values: np.ndarray | None, n: int) -> np.ndarray:
    return np.ones(n, dtype=np.float32) if values is None else values


def _checked_weight(value: float) -> np.float32:
    if not 0 <= value <= float(np.finfo(np.float32).max):
        raise ValueError("weight must be nonnegative and fit in float32")
    return np.float32(value)
