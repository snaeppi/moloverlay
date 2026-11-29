from __future__ import annotations

import numpy as np

from metalrocs import _core
from metalrocs._shapeset import _as_float64_array, _as_uint32_offsets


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
    if transform is None:
        aligned_fit = fit - origin
    else:
        matrices = _as_float64_array(transform, "transform")
        if matrices.shape == (4, 4):
            aligned_fit = fit @ matrices[:3, :3].T + (matrices[:3, 3] - origin)
        elif matrices.shape == (len(offsets) - 1, 4, 4):
            aligned_fit = np.empty_like(fit)
            for begin, end, matrix in zip(offsets[:-1], offsets[1:], matrices, strict=True):
                aligned_fit[begin:end] = fit[begin:end] @ matrix[:3, :3].T + (matrix[:3, 3] - origin)
        else:
            raise ValueError("transform must have shape (4, 4) or (N, 4, 4)")
        if not np.allclose(matrices[..., 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0):
            raise ValueError("transform must have a homogeneous last row")

    scale = max(np.abs(q_charge).max(), np.abs(f_charge).max()) or 1.0
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        query_points = np.column_stack([query - origin, q_charge / scale]).astype(np.float32)
        fit_points = np.column_stack([aligned_fit, f_charge / scale]).astype(np.float32)
    if not np.isfinite(query_points).all() or not np.isfinite(fit_points).all():
        raise ValueError("relative electrostatic coordinates must fit in float32")
    return _core.electrostatic_score(query_points, fit_points, offsets)
