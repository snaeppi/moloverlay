from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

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
        from metalrocs._rdkit_io import FEATURE_SMARTS

        definitions = dict(FEATURE_SMARTS)
        definitions["ring"] = ("[a]1[a][a][a][a]1", "[a]1[a][a][a][a][a]1")
        definitions["hydrophobe"] = "[$([C;!$(C=[O,N,S]);!$(C-[O,N,S])]),a,F,Cl,Br,I]"
        interactions = np.eye(6)
        for a, b, value in ((0, 3, 0.35), (1, 4, 0.35), (2, 5, 0.25)):
            interactions[a, b] = interactions[b, a] = value
        return cls(definitions, radii=(1.0, 1.0, 1.25, 1.1, 1.1, 1.3), interactions=interactions)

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
