"""Quiet, near-solar-minimum trapped protons, Kuznetsov & Nikolayeva (2012).

DOI 10.1134/S0010952512010054, equations (2), (5)–(8). For the ambiguous
denominator below (7) see MPEI dissertation 368, p. 21, equation (1.18).
No AP8 coordinates, solar interpolation or orbital weighting in this module.
"""

from __future__ import annotations

from math import ceil, log, pi

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
MIN_L, MAX_L = 1.14, 1.40
MIN_MEV, MAX_MEV = 0.03, 140.0
_MU, _MU_WEIGHTS = np.polynomial.legendre.leggauss(24)
_ENERGY, _E_WEIGHTS = np.polynomial.legendre.leggauss(8)


def _validate(x: Array, low: float, high: float, name: str) -> None:
    if not x.size or not np.isfinite(x).all() or np.any((x < low) | (x > high)):
        raise ValueError(f"KN2012: {name} outside [{low}, {high}].")


def _loss_cone(shell: Array) -> Array:
    return np.deg2rad(132.0 / (1.0 + 6.0 * np.log(shell)))


def _perpendicular(energy: Array, shell: Array) -> Array:
    low = 1.0 / (50.0 + 0.1 * energy + 1600.0 * energy**2.8)
    high = 1.0 / (110000.0 - 7100.0 * energy + 170.0 * energy**2)
    scale = np.where(shell <= 1.2, 1.0, (1.2 / shell)**3)
    return (low + high) * np.exp(75.0 * (shell - 1.0) * scale)


def _exponent(energy: Array, shell: Array) -> Array:
    a = 2.45 - 0.645 * shell**7.25
    b = 0.023 / (shell - 0.814)
    return np.where(shell <= 1.2, 2.85 - a / energy**b, 2.85)


def _pitch_factor(pitch: Array, cone: Array) -> Array:
    # alpha0 - chi * alpha_c = pi/2 * (alpha0 - alpha_c)/(pi/2 - alpha_c).
    return np.sin((pi / 2) * np.maximum(pitch - cone, 0.0) / (pi / 2 - cone))


def directional_flux(energy_mev: float, shell: float, pitch_deg: float) -> float:
    """Equatorial directional differential flux, cm^-2 s^-1 sr^-1 MeV^-1."""
    e, l_shell, angle = (np.asarray(x, dtype=float) for x in (energy_mev, shell, pitch_deg))
    _validate(e, MIN_MEV, MAX_MEV, "MeV")
    _validate(l_shell, MIN_L, MAX_L, "L")
    _validate(angle, 0.0, 90.0, "equatorial pitch angle")
    factor = _pitch_factor(np.deg2rad(angle), _loss_cone(l_shell))
    return float(_perpendicular(e, l_shell) * factor**_exponent(e, l_shell))


def _energy_rule(edges: Array) -> tuple[Array, Array, NDArray[np.intp]]:
    # Subdivide wide user bands so their quadrature has at least the same
    # resolution as a native AP8 bin. Weights include division by band width.
    nodes: list[float] = []
    weights: list[float] = []
    starts: list[int] = []
    for lo, hi in zip(edges, edges[1:]):
        starts.append(len(nodes))
        parts = max(1, ceil(log(hi / lo) / log(1.3)))
        cuts = np.geomspace(lo, hi, parts + 1)
        for a, b in zip(cuts, cuts[1:]):
            nodes.extend(a + (b - a) * (1.0 + _ENERGY) / 2)
            weights.extend(_E_WEIGHTS * ((b - a) / (2 * (hi - lo))))
    return np.array(nodes), np.array(weights), np.array(starts, dtype=np.intp)


def omnidirectional_bins(shell: Array, ratio: Array, edges_mev: tuple[float, ...]) -> Array:
    """Local 4π differential flux averaged over energy bins, cm^-2 s^-1 MeV^-1.

    Each row needs its own L and B/B0 with B0 = 30000/L³ nT (p. 14).
    Gyrotropy and equal populations in both field directions are assumed.
    Outside the empirical domain a caller must retain a separate support mask.
    """
    shell, ratio = np.asarray(shell, dtype=float), np.asarray(ratio, dtype=float)
    edges = np.asarray(edges_mev, dtype=float)
    if shell.ndim != 1 or shell.shape != ratio.shape:
        raise ValueError("KN2012 requires paired coordinate vectors.")
    if edges.ndim != 1 or edges.size < 2 or not (np.diff(edges) > 0).all():
        raise ValueError("KN2012 requires strictly increasing energy edges.")
    _validate(shell, MIN_L, MAX_L, "L")
    _validate(ratio, 1.0, np.inf, "B/B0")
    _validate(edges, MIN_MEV, MAX_MEV, "MeV")

    # mu = cos(local pitch). Both hemispheres and azimuth give 4 pi dmu.
    # Integrate only outside the loss cone, including narrow grazing intervals.
    cone = _loss_cone(shell)
    limit = np.sqrt(np.maximum(0.0, 1.0 - ratio * np.sin(cone)**2))
    result = np.zeros((len(shell), len(edges) - 1))
    active = np.flatnonzero(limit > 0)
    energies, weights, starts = _energy_rule(edges)
    block = max(1, 1_000_000 // (len(_MU) * len(energies)))
    for offset in range(0, len(active), block):
        i = active[offset:offset + block]
        mu = limit[i, None] * (1.0 + _MU) / 2
        alpha0 = np.arcsin(np.sqrt((1.0 - mu**2) / ratio[i, None]))
        factor = _pitch_factor(alpha0, cone[i, None])
        a = _exponent(energies, shell[i, None])
        angular = np.einsum("ijk,k->ij", factor[:, None, :]**a[:, :, None], _MU_WEIGHTS)
        flux = (2 * pi * limit[i, None]) * angular * _perpendicular(energies, shell[i, None])
        result[i] = np.add.reduceat(flux * weights, starts, axis=1)
    return result
