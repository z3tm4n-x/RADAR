"""Finite-support primary ion transport shared by CATIMA and legacy replay."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from math import fsum, isfinite
from numbers import Real

from radar.core.spectra import Spectrum1D
from radar.core.types import SpectrumOrdinateBasis


def _finite(value: float, name: str, *, positive: bool = False) -> None:
    try:
        invalid = (isinstance(value, bool) or not isinstance(value, Real)
                   or not isfinite(value) or (value <= 0 if positive else value < 0))
    except OverflowError:
        invalid = True
    if invalid:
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
    a, b = _source_support(source)
    lower, upper = max(a, lower), min(b, upper)
    if lower >= upper:
        return 0.0
    binned = source.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
    nodes = source.bin_edges if binned else source.x
    assert nodes is not None
    start = min(bisect_right(nodes, lower) - 1, len(nodes) - 2)
    terms = []
    for i in range(start, len(nodes) - 1):
        lo, hi = max(lower, nodes[i]), min(upper, nodes[i + 1])
        if hi > lo:
            if binned:
                value = source.y[i] * (hi - lo)
            else:
                yl = _linear(lo, nodes, source.y)
                yr = _linear(hi, nodes, source.y)
                value = (0.5 * yl + 0.5 * yr) * (hi - lo)
            _finite(value, "integral term")
            terms.append(value)
        if nodes[i + 1] >= upper:
            break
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
