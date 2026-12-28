"""Finite-support primary ion transport shared by CATIMA and legacy replay."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from math import fsum, isfinite
from numbers import Real

from radar.core.spectra import Spectrum1D
from radar.core.types import SpectrumOrdinateBasis


def _is_nonnegative(value: float) -> bool:
    """Keep Real support, but avoid the ABC lookup per native float in the grids."""
    if type(value) is float:
        return isfinite(value) and value >= 0.
    try:
        return (not isinstance(value, bool) and isinstance(value, Real)
                and isfinite(value) and value >= 0)
    except OverflowError:
        return False


def _finite(value: float, name: str, *, positive: bool = False) -> None:
    if not _is_nonnegative(value) or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}.")


def _grid(values: tuple[float, ...], name: str) -> None:
    if not isinstance(values, tuple) or len(values) < 2:
        raise ValueError(f"{name} must be an immutable tuple with at least two nodes.")
    for value in values:
        _finite(value, name, positive=True)
    if any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError(f"{name} must increase strictly.")


def _linear(x: float, xp: tuple[float, ...], yp: tuple[float, ...]) -> float:
    """Bounded interpolation; endpoints are returned bit-for-bit, no extrapolation."""
    if not isfinite(x) or x < xp[0] or x > xp[-1]:
        raise ValueError("Interpolation outside candidate support.")
    i = min(bisect_right(xp, x) - 1, len(xp) - 2)
    return _linear_on_segment(x, xp, yp, i)


def _linear_on_segment(x: float, xp: tuple[float, ...], yp: tuple[float, ...], i: int) -> float:
    """Interpolate on the already located segment i, including both endpoints."""
    if x == xp[i]:
        return yp[i]
    if x == xp[i + 1]:
        return yp[i + 1]
    f = (x - xp[i]) / (xp[i + 1] - xp[i])
    return (1 - f) * yp[i] + f * yp[i + 1]


def _source_support(source: Spectrum1D) -> tuple[float, float]:
    nodes = source.bin_edges if source.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE else source.x
    assert nodes is not None
    return nodes[0], nodes[-1]


def _source_integral(source: Spectrum1D, lower: float, upper: float) -> float:
    """Local sums, not differences of large cumulative integrals in tiny tails."""
    binned = source.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
    nodes = source.bin_edges if binned else source.x
    assert nodes is not None
    lower, upper = max(nodes[0], lower), min(nodes[-1], upper)
    if lower >= upper:
        return 0.0
    i = bisect_right(nodes, lower) - 1
    terms = []
    while lower < upper:
        right = min(upper, nodes[i + 1])
        if binned:
            value = source.y[i] * (right - lower)
        else:
            yl = _linear_on_segment(lower, nodes, source.y, i)
            yr = _linear_on_segment(right, nodes, source.y, i)
            value = (0.5 * yl + 0.5 * yr) * (right - lower)
        _finite(value, "integral term")
        terms.append(value)
        lower = right
        i += 1
    result = fsum(terms)
    _finite(result, "source integral")
    return result


@dataclass(frozen=True)
class PrimaryTransportLedger:
    source_integral: float
    supported_exit_integral: float
    represented_integral: float
    below_output_window_integral: float
    above_output_window_integral: float
    outside_al_domain_integral: float
    unresolved_low_residual_integral: float
    balance_residual: float
    # This ledger covers only the source's declared finite interval.
    source_tails_known: bool = field(default=False, init=False)
    stopped_particle_classification_established: bool = field(default=False, init=False)
