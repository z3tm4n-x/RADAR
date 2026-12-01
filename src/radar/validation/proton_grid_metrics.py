"""Finite-window grid geometry and integral diagnostics, not transport physics.

A log-uniform family has nested edges in real arithmetic. The production
centre-to-edge operator uses binary64 log/exp, so its derived edges can differ
by roundoff. Callers must compute one comparison window from the intersection
of ALL derived domains, not pretend that requested outer edges were exact.

Bin-average metrics integrate the represented histogram. Clipping a bin uses
its constant represented density, not a physical sub-bin distribution or a
bound on an unknown tail. Uncovered parts of a requested window stay unknown;
no extrapolation, zero-fill, time factor or release decision is applied here.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import exp, fsum, isfinite, log, ulp
from numbers import Real
from typing import TypedDict

from radar.core.spectra import Spectrum1D
from radar.core.types import (
    Particle,
    SpectrumAxisKind,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.shielding.proton_al import (
    log_bin_edges_from_centers,
    validate_proton_output_energy_centers,
)

MAX_OUTPUT_BINS = 4096
MAX_OUTER_EDGE_DRIFT_ULP = 64


class BinAverageFixedWindowMetrics(TypedDict):
    """JSON-safe geometric counts; None means the full window is not covered."""

    target_window_lower_mev: float
    target_window_upper_mev: float
    actual_lower_mev: float
    actual_upper_mev: float
    lower_edge_offset_ulp: float
    upper_edge_offset_ulp: float
    normalized_edge_offsets: tuple[float, float]
    actual_bin_integral: float
    covered_window_integral: float
    integrated_window_value: float | None
    fully_covered: bool
    covered_window_width_mev: float
    uncovered_lower_width_mev: float
    uncovered_upper_width_mev: float
    uncovered_width_mev: float
    known_below_window_width_mev: float
    known_above_window_width_mev: float
    known_below_window_integral: float
    known_above_window_integral: float
    integral_unit: str
    physical_sub_bin_distribution_known: bool
    unknown_tail_bound_available: bool


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive real number, not bool.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be representable as a finite float.") from error
    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive real number.")
    return result


def _window(lower: float, upper: float) -> tuple[float, float]:
    lower = _positive_real(lower, "Window lower bound")
    upper = _positive_real(upper, "Window upper bound")
    if upper <= lower:
        raise ValueError("Window upper bound must be strictly larger than its lower bound.")
    return lower, upper


def _finite(value: float, name: str) -> float:
    if not isfinite(value):
        raise ValueError(f"{name} is not representable as a finite float.")
    return value


def _sum(values: Iterable[float]) -> float:
    try:
        result = fsum(values)
    except (OverflowError, ValueError) as error:
        raise ValueError("Integral is not representable as a finite float.") from error
    return _finite(result, "Integral")


def build_fixed_window_centers(lower: float, upper: float, bins: int) -> tuple[float, ...]:
    """Build log-uniform bin centres with at most 64-ULP outer-edge roundoff.

    The requested window is NOT silently changed to fit representable output
    bins. A collapsed centre/edge, overflow or excessive endpoint drift raises
    ValueError. Refinement of a historical nonuniform grid is a NEW family,
    including its coarsest level, not the old grid with more nodes inserted.
    """
    lower, upper = _window(lower, upper)
    if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= MAX_OUTPUT_BINS:
        raise ValueError(f"Output bin count must be an integer from 2 to {MAX_OUTPUT_BINS}.")
    log_lower, log_upper = log(lower), log(upper)
    if log_upper <= log_lower:
        raise ValueError("Logarithmic window is not representably nonzero.")
    try:
        centers = tuple(
            exp(log_lower + (index + 0.5) * (log_upper - log_lower) / bins)
            for index in range(bins)
        )
        validate_proton_output_energy_centers(centers)
        edges = log_bin_edges_from_centers(centers)
    except (OverflowError, ValueError) as error:
        raise ValueError("Fixed-window centres require representable production log-bin edges.") from error
    if any(
        abs(actual - requested) > MAX_OUTER_EDGE_DRIFT_ULP * ulp(requested)
        for actual, requested in ((edges[0], lower), (edges[-1], upper))
    ):
        raise ValueError("Derived outer-edge drift exceeds the 64-ULP roundoff budget.")
    return centers


def _validate_density(spectrum: Spectrum1D, basis: SpectrumOrdinateBasis) -> Unit:
    if not isinstance(spectrum, Spectrum1D):
        raise ValueError("Grid metrics require a Spectrum1D.")
    if spectrum.ordinate_basis is not basis:
        raise ValueError(f"Grid metrics require {basis.value} ordinates.")
    if (spectrum.particle is not Particle.PROTON or spectrum.x_unit is not Unit.MEV
            or spectrum.axis_kind not in (None, SpectrumAxisKind.KINETIC_ENERGY)):
        raise ValueError("Grid metrics require proton kinetic-energy spectra in MeV.")
    if spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE:
        expected_unit, integral_unit = Unit.DIFFERENTIAL_FLUENCE, Unit.INTEGRAL_FLUENCE
    elif spectrum.quantity in (
        SpectrumQuantity.DIFFERENTIAL_FLUX,
        SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
        SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
        SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
    ):
        expected_unit, integral_unit = Unit.DIFFERENTIAL_FLUX, Unit.INTEGRAL_FLUX
    else:
        raise ValueError("Grid metrics require differential energy fluence or flux.")
    if spectrum.y_unit is not expected_unit:
        raise ValueError("Spectrum ordinate unit does not match its differential quantity.")
    for value in spectrum.x:
        _positive_real(value, "Spectrum energy")
    if any(isinstance(value, bool) or not isinstance(value, Real)
           or not isfinite(value) or value < 0.0 for value in spectrum.y):
        raise ValueError("Spectrum ordinates must be finite nonnegative real values, not bool.")
    return integral_unit


def bin_average_fixed_window_metrics(
    spectrum: Spectrum1D, lower: float, upper: float,
) -> BinAverageFixedWindowMetrics:
    """Integrate histogram bins and account explicitly for window coverage.

    ``covered_window_integral`` is only the represented intersection. The
    full ``integrated_window_value`` is None whenever ANY part of the window
    is uncovered, even a one-ULP strip beside a zero-valued edge bin. The
    signed offsets use actual minus requested endpoints; no tolerance makes
    a missing strip disappear. This geometric coverage says nothing about
    source/transport completeness or permission for normative release.
    """
    lower, upper = _window(lower, upper)
    integral_unit = _validate_density(spectrum, SpectrumOrdinateBasis.BIN_AVERAGE)
    edges = spectrum.bin_edges
    assert edges is not None
    for edge in edges:
        _positive_real(edge, "Spectrum bin edge")
    actual_lower, actual_upper = edges[0], edges[-1]
    window_width = upper - lower

    def area(a: float, b: float) -> float:
        return _sum(
            value * max(0.0, min(right, b) - max(left, a))
            for left, right, value in zip(edges, edges[1:], spectrum.y)
        )

    covered = area(lower, upper)
    below = area(actual_lower, min(actual_upper, lower))
    above = area(max(actual_lower, upper), actual_upper)
    uncovered_lower = max(0.0, min(upper, actual_lower) - lower)
    uncovered_upper = max(0.0, upper - max(lower, actual_upper))
    fully_covered = actual_lower <= lower and upper <= actual_upper
    return {
        "target_window_lower_mev": lower,
        "target_window_upper_mev": upper,
        "actual_lower_mev": actual_lower,
        "actual_upper_mev": actual_upper,
        "lower_edge_offset_ulp": _finite((actual_lower - lower) / ulp(lower), "Lower ULP offset"),
        "upper_edge_offset_ulp": _finite((actual_upper - upper) / ulp(upper), "Upper ULP offset"),
        "normalized_edge_offsets": (
            _finite((actual_lower - lower) / window_width, "Lower normalized offset"),
            _finite((actual_upper - upper) / window_width, "Upper normalized offset"),
        ),
        "actual_bin_integral": area(actual_lower, actual_upper),
        "covered_window_integral": covered,
        "integrated_window_value": covered if fully_covered else None,
        "fully_covered": fully_covered,
        "covered_window_width_mev": max(0.0, min(upper, actual_upper) - max(lower, actual_lower)),
        "uncovered_lower_width_mev": uncovered_lower,
        "uncovered_upper_width_mev": uncovered_upper,
        "uncovered_width_mev": uncovered_lower + uncovered_upper,
        "known_below_window_width_mev": max(0.0, min(actual_upper, lower) - actual_lower),
        "known_above_window_width_mev": max(0.0, actual_upper - max(actual_lower, upper)),
        "known_below_window_integral": below,
        "known_above_window_integral": above,
        "integral_unit": integral_unit.value,
        "physical_sub_bin_distribution_known": False,
        "unknown_tail_bound_available": False,
    }


def point_source_trapezoid_integral(spectrum: Spectrum1D) -> float:
    """Integrate the full original piecewise-linear point source on its support.

    Every adjacent guard interval is retained. This is not a new source-model
    evaluation or a source-tail closure and does not apply mission duration.
    """
    _validate_density(spectrum, SpectrumOrdinateBasis.POINT_SAMPLE)
    if len(spectrum.x) < 2:
        raise ValueError("Point-source integration needs at least two samples.")
    return _sum(
        (right - left) * (0.5 * left_value + 0.5 * right_value)
        for left, right, left_value, right_value in zip(
            spectrum.x, spectrum.x[1:], spectrum.y, spectrum.y[1:],
        )
    )
