from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

P = 2.7
KAPPA = math.pi / (4 * math.pi / (3 * P)) ** (2 / 3)
COLOR_RADIUS = 1.08265
MAX_FEATURE_TYPE = 31


@dataclass(frozen=True, init=False)
class ColorForceField:
    """Ordered color types with SMARTS, per-type radii, and pair interactions.

    Types are numbered from one in the order of ``definitions``. Every SMARTS
    match places a feature at the mean position of its atoms. An empty SMARTS
    sequence defines a type that can be placed explicitly through arrays.
    The interaction matrix must be positive semidefinite.
    """

    names: tuple[str, ...]
    smarts: tuple[tuple[str, ...], ...]
    radii: tuple[float, ...]
    interactions: tuple[tuple[float, ...], ...]

    def __init__(
        self,
        definitions: Mapping[str, str | Sequence[str]],
        *,
        radii: Sequence[float] | None = None,
        interactions: Sequence[Sequence[float]] | None = None,
    ) -> None:
        if not isinstance(definitions, Mapping):
            raise TypeError("definitions must map color type names to SMARTS")
        names = tuple(definitions)
        size = len(names)
        if not 1 <= size <= MAX_FEATURE_TYPE or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("define between 1 and 31 named color types")
        patterns = tuple((v,) if isinstance(v, str) else tuple(v) for v in definitions.values())
        if any(not isinstance(p, str) or not p for family in patterns for p in family):
            raise ValueError("color definitions must contain nonempty SMARTS strings")
        radius_array = np.full(size, COLOR_RADIUS) if radii is None else np.asarray(radii)
        if radius_array.shape != (size,):
            raise ValueError("radii must contain one radius per color type")
        _alphas(radius_array, "color radii")

        weights = np.eye(size, dtype=np.float32) if interactions is None else np.asarray(interactions)
        if weights.shape != (size, size) or weights.dtype.kind not in "fiu":
            raise ValueError("interactions must be a real square matrix with one row per color type")
        if not np.array_equal(weights, weights.T) or np.any(weights.diagonal() <= 0):
            raise ValueError("interactions must be symmetric with a positive diagonal")
        with np.errstate(over="ignore", under="ignore"):
            weights = weights.astype(np.float32)
        if not np.isfinite(weights).all() or np.any(weights.diagonal() == 0):
            raise ValueError("interactions must fit in float32")
        scales = np.sqrt(weights.diagonal().astype(np.float64))
        correlation = weights / np.outer(scales, scales)
        if np.linalg.eigvalsh(correlation)[0] < -1e-7:
            raise ValueError("interactions must be positive semidefinite")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "smarts", patterns)
        object.__setattr__(self, "radii", tuple(map(float, radius_array)))
        object.__setattr__(self, "interactions", tuple(tuple(map(float, row)) for row in weights))

    def type_id(self, name: str) -> int:
        """Return the numeric feature type used by ``ShapeSet.from_arrays``."""
        return self.names.index(name) + 1

    @classmethod
    def mills_dean(cls) -> ColorForceField:
        """Build the open Mills-Dean-style preset with hydrophobes."""
        from moloverlay._rdkit_io import FEATURE_SMARTS

        definitions = dict(FEATURE_SMARTS)
        definitions["ring"] = ("[a]1[a][a][a][a]1", "[a]1[a][a][a][a][a]1")
        definitions["hydrophobe"] = "[$([C;!$(C=[O,N,S]);!$(C-[O,N,S])]),a,F,Cl,Br,I]"
        interactions = np.eye(6)
        for a, b, value in ((0, 3, 0.35), (1, 4, 0.35), (2, 5, 0.25)):
            interactions[a, b] = interactions[b, a] = value
        return cls(definitions, radii=(1.0, 1.0, 1.25, 1.1, 1.1, 1.3), interactions=interactions)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible dictionary representation of the force field."""
        return {
            "names": list(self.names),
            "definitions": {name: list(patterns) for name, patterns in zip(self.names, self.smarts, strict=True)},
            "radii": list(self.radii),
            "interactions": [list(row) for row in self.interactions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ColorForceField:
        """Build a ``ColorForceField`` from a dictionary produced by ``to_dict``."""
        if not isinstance(data, Mapping):
            raise ValueError("color force-field data must be a mapping")
        unknown = set(data) - {"names", "definitions", "radii", "interactions"}
        if unknown:
            raise ValueError(f"unknown color force-field keys: {', '.join(sorted(map(str, unknown)))}")
        definitions = data.get("definitions")
        if not isinstance(definitions, Mapping):
            raise ValueError("color force-field data requires a definitions mapping")
        if any(not isinstance(value, (str, list)) for value in definitions.values()):
            raise ValueError("color definitions in dictionary form must be SMARTS strings or lists")
        if "names" in data:
            names = data["names"]
            if (
                not _is_sequence(names)
                or any(not isinstance(n, str) or not n for n in names)
                or len(set(names)) != len(names)
                or set(names) != set(definitions)
            ):
                raise ValueError("names must list every color type in definitions without duplicates")
            definitions = {name: definitions[name] for name in names}
        radii = data.get("radii")
        if radii is not None:
            if not _is_sequence(radii) or any(_is_bool(v) for v in radii):
                raise ValueError("radii must be a sequence of positive real numbers")
        interactions = data.get("interactions")
        if interactions is not None:
            if not _is_sequence(interactions) or any(
                not _is_sequence(row) or any(_is_bool(v) for v in row) for row in interactions
            ):
                raise ValueError("interactions must be a 2D sequence of real numbers")
        return cls(definitions, radii=radii, interactions=interactions)

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize the force field as a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    @classmethod
    def from_json(cls, text: str | bytes | bytearray) -> ColorForceField:
        """Deserialize a ``ColorForceField`` from JSON text."""
        if not isinstance(text, (str, bytes, bytearray)):
            raise ValueError("invalid color force-field JSON")
        try:
            data = json.loads(
                text,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
        except (json.JSONDecodeError, UnicodeError, RecursionError, TypeError) as exc:
            raise ValueError("invalid color force-field JSON") from exc
        return cls.from_dict(data)

    def save(self, path: str | PathLike[str]) -> None:
        """Write the force field as JSON atomically."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_json(indent=2) + "\n"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=target.parent, prefix=".moloverlay-", suffix=".tmp", delete=False
            ) as f:
                tmp_path = Path(f.name)
                f.write(payload)
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | PathLike[str]) -> ColorForceField:
        """Load a ``ColorForceField`` from a JSON file written by ``save``."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def _gpu_parameters(self) -> np.ndarray:
        size = len(self.names)
        packed = np.zeros((33, 32), dtype=np.float32)
        packed[0, 1:size + 1] = _alphas(np.asarray(self.radii), "color radii")
        packed[2:size + 2, 1:size + 1] = self.interactions
        return packed.ravel()

    def _encode(self) -> np.ndarray:
        payload = json.dumps([self.names, self.smarts, self.radii, self.interactions], separators=(",", ":"))
        return np.frombuffer(payload.encode("utf-8"), dtype=np.uint8)

    @classmethod
    def _decode(cls, value: np.ndarray) -> ColorForceField:
        try:
            if value.dtype != np.uint8 or value.ndim != 1:
                raise ValueError("expected a byte array")
            names, smarts, radii, weights = json.loads(value.tobytes())
            definitions = dict(zip(names, smarts, strict=True))
            if len(definitions) != len(names):
                raise ValueError("duplicate color types")
            return cls(definitions, radii=radii, interactions=weights)
        except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError) as exc:
            raise ValueError("invalid color force-field section") from exc


def _alphas(radii: np.ndarray, name: str) -> np.ndarray:
    if radii.dtype.kind not in "fiu" or np.any(radii <= 0):
        raise ValueError(f"{name} must be positive real numbers")
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        alpha = KAPPA / np.square(radii.astype(np.float64))
    if not np.isfinite(alpha).all() or np.any((alpha < 1e-12) | (alpha > 1e12)):
        raise ValueError(f"{name} out of supported float32 range")
    return alpha


def _is_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview))


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"unsupported JSON constant {token!r}")
