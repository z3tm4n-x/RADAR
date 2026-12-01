"""Independent geometry/count tests for diagnostic proton output-grid refinement."""

from __future__ import annotations

from dataclasses import asdict, replace
from decimal import Decimal, localcontext
import json
from math import fsum, inf, isfinite, nextafter, sqrt, ulp
from typing import Any

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
from radar.core.spectra import Spectrum1D
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumCompleteness,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit
from radar.shielding.proton_al import (
    log_bin_edges_from_centers,
    validate_proton_output_energy_centers,
)
from radar.validation.proton_grid_metrics import (
    MAX_OUTER_EDGE_DRIFT_ULP,
    MAX_OUTPUT_BINS,
    bin_average_fixed_window_metrics,
    build_fixed_window_centers,
    point_source_trapezoid_integral,
)


def _histogram(
    *, edges: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
    values: tuple[float, ...] = (2.0, 3.0, 5.0),
    mode: AssessmentMode = AssessmentMode.PEAK,
) -> Spectrum1D:
    cumulative = mode is AssessmentMode.CUMULATIVE
    return Spectrum1D(
        x=tuple(sqrt(a*b) for a, b in zip(edges, edges[1:])), y=values,
        x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUENCE if cumulative else Unit.DIFFERENTIAL_FLUX,
        quantity=(SpectrumQuantity.DIFFERENTIAL_FLUENCE if cumulative
                  else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX),
        particle=Particle.PROTON, source=RadiationSource.GCR, model="analytic_test_only",
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY,
        assessment_mode=mode, mission_duration_s=123456.0 if cumulative else None,
        temporal_basis=TemporalBasis.MISSION_TOTAL if cumulative else TemporalBasis.SOURCE_MAXIMUM,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE, bin_edges=edges,
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("Analytic diagnostic test fixture, not physical qualification.",),
    )


def _point_source(mode: AssessmentMode = AssessmentMode.PEAK) -> Spectrum1D:
    return replace(
        _histogram(mode=mode), x=(1.0, 2.0, nextafter(2.0, inf), 8.0),
        y=(1.0, 1.0, 7.0, 7.0), ordinate_basis=SpectrumOrdinateBasis.POINT_SAMPLE,
        bin_edges=None,
    )


@pytest.mark.parametrize("bins", [2, 3, 81, 162, 324, MAX_OUTPUT_BINS])
def test_log_uniform_centres_match_independent_decimal_geometry(bins: int) -> None:
    lower, upper = 0.5, 80000.0
    centers = build_fixed_window_centers(lower, upper, bins)
    validate_proton_output_energy_centers(centers)
    assert isinstance(centers, tuple) and len(centers) == bins
    edges = log_bin_edges_from_centers(centers)
    with localcontext() as context:
        context.prec = 70
        a, b = Decimal.from_float(lower), Decimal.from_float(upper)
        width = b.ln() - a.ln()
        for index in (0, bins // 2, bins - 1):
            exact = (a.ln() + (Decimal(index) + Decimal("0.5")) * width / bins).exp()
            assert abs(centers[index] - float(exact)) <= 32 * ulp(float(exact))
    assert abs(edges[0] - lower) <= MAX_OUTER_EDGE_DRIFT_ULP * ulp(lower)
    assert abs(edges[-1] - upper) <= MAX_OUTER_EDGE_DRIFT_ULP * ulp(upper)


def test_full_family_uses_one_shared_window_and_does_not_claim_exact_old_grid() -> None:
    old = DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    old_edges = log_bin_edges_from_centers(old)
    family = tuple(build_fixed_window_centers(old_edges[0], old_edges[-1], n)
                   for n in (81, 162, 324))
    edge_family = tuple(log_bin_edges_from_centers(grid) for grid in family)
    assert family[0] != old  # The old 81-node grid is not globally log-uniform.
    lower = max(edges[0] for edges in edge_family)
    upper = min(edges[-1] for edges in edge_family)
    for edges in edge_family:
        spectrum = _histogram(edges=edges, values=(2.0,) * (len(edges)-1))
        result = bin_average_fixed_window_metrics(spectrum, lower, upper)
        assert result["fully_covered"] is True
        assert result["uncovered_width_mev"] == 0.0
        assert result["integrated_window_value"] == pytest.approx(2.0*(upper-lower), rel=2e-15)
        assert result["actual_bin_integral"] == pytest.approx(2.0*(edges[-1]-edges[0]), rel=2e-15)
        # A known rectangular strip is outside this comparison window; no
        # physical extrapolation is supplied for any requested-window gap.
        assert result["unknown_tail_bound_available"] is False
        assert result["physical_sub_bin_distribution_known"] is False
    for coarse, fine in zip(edge_family, edge_family[1:]):
        assert len(fine) == 2*len(coarse)-1
        assert all(abs(a-b) <= 64*ulp(a) for a, b in zip(coarse, fine[::2]))
    requested_metrics = tuple(
        bin_average_fixed_window_metrics(
            _histogram(edges=edges, values=(1.0,)*(len(edges)-1)), old_edges[0], old_edges[-1],
        ) for edges in edge_family
    )
    # Inspect any binary64 gap exactly, without an isclose-based coverage flag.
    for edges, result in zip(edge_family, requested_metrics):
        fully_covered = edges[0] <= old_edges[0] and old_edges[-1] <= edges[-1]
        assert result["fully_covered"] is fully_covered
        if not fully_covered:
            assert result["integrated_window_value"] is None
            assert result["uncovered_width_mev"] > 0.0


@pytest.mark.parametrize("mode", [AssessmentMode.PEAK, AssessmentMode.CUMULATIVE])
def test_histogram_clipping_has_independent_exact_area_and_does_not_modify_source(
    mode: AssessmentMode,
) -> None:
    spectrum = _histogram(mode=mode)
    before = asdict(spectrum)
    result = bin_average_fixed_window_metrics(spectrum, 1.5, 6.0)
    assert result["actual_bin_integral"] == 28.0
    assert result["covered_window_integral"] == result["integrated_window_value"] == 17.0
    assert result["known_below_window_integral"] == 1.0
    assert result["known_above_window_integral"] == 10.0
    assert result["covered_window_width_mev"] == 4.5
    assert result["known_below_window_width_mev"] == 0.5
    assert result["known_above_window_width_mev"] == 2.0
    assert result["uncovered_width_mev"] == 0.0
    assert result["normalized_edge_offsets"] == (-0.5/4.5, 2.0/4.5)
    assert result["lower_edge_offset_ulp"] == -0.5/ulp(1.5)
    assert result["upper_edge_offset_ulp"] == 2.0/ulp(6.0)
    assert result["integral_unit"] == (
        Unit.INTEGRAL_FLUENCE.value if mode is AssessmentMode.CUMULATIVE
        else Unit.INTEGRAL_FLUX.value
    )
    assert fsum((result["known_below_window_integral"], result["covered_window_integral"],
                 result["known_above_window_integral"])) == result["actual_bin_integral"]
    assert asdict(spectrum) == before
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("lower,upper,covered,gap_lower,gap_upper,below,above", [
    (0.5, 10.0, 28.0, 0.5, 2.0, 0.0, 0.0),
    (0.5, 3.0, 5.0, 0.5, 0.0, 0.0, 23.0),
    (3.0, 10.0, 23.0, 0.0, 2.0, 5.0, 0.0),
    (0.25, 0.5, 0.0, 0.25, 0.0, 0.0, 28.0),
    (10.0, 11.0, 0.0, 0.0, 1.0, 28.0, 0.0),
])
def test_uncovered_strips_are_unknown_not_silently_zero(
    lower: float, upper: float, covered: float, gap_lower: float, gap_upper: float,
    below: float, above: float,
) -> None:
    result = bin_average_fixed_window_metrics(_histogram(), lower, upper)
    assert result["integrated_window_value"] is None
    assert result["fully_covered"] is False
    assert result["covered_window_integral"] == covered
    assert result["uncovered_lower_width_mev"] == gap_lower
    assert result["uncovered_upper_width_mev"] == gap_upper
    assert result["uncovered_width_mev"] == gap_lower + gap_upper
    assert result["covered_window_width_mev"] + gap_lower + gap_upper == upper-lower
    assert result["known_below_window_integral"] == below
    assert result["known_above_window_integral"] == above


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_even_one_ulp_of_uncovered_zero_density_is_unknown(side: str) -> None:
    spectrum = _histogram(values=(0.0, 0.0, 0.0))
    lower = nextafter(1.0, 0.0) if side == "lower" else 1.0
    upper = nextafter(8.0, inf) if side == "upper" else 8.0
    result = bin_average_fixed_window_metrics(spectrum, lower, upper)
    assert result["covered_window_integral"] == result["actual_bin_integral"] == 0.0
    assert result["integrated_window_value"] is None
    assert not result["fully_covered"]
    assert result["uncovered_width_mev"] > 0.0


@pytest.mark.parametrize("mode", [AssessmentMode.PEAK, AssessmentMode.CUMULATIVE])
def test_point_source_integral_retains_adjacent_guard_and_has_no_time_multiplier(
    mode: AssessmentMode,
) -> None:
    spectrum = _point_source(mode)
    before = asdict(spectrum)
    with localcontext() as context:
        context.prec = 90
        left, right = Decimal.from_float(spectrum.x[1]), Decimal.from_float(spectrum.x[2])
        expected = float(left-Decimal(1) + Decimal(4)*(right-left) + Decimal(7)*(Decimal(8)-right))
    assert point_source_trapezoid_integral(spectrum) == expected
    coarsened = replace(spectrum, x=(1.0, 2.0, 8.0), y=(1.0, 1.0, 7.0))
    assert point_source_trapezoid_integral(coarsened) != expected
    assert asdict(spectrum) == before


def test_point_source_stays_finite_when_naive_ordinate_sum_would_overflow() -> None:
    spectrum = replace(_point_source(), x=(1.0, 1.25), y=(1e308, 1e308))
    assert point_source_trapezoid_integral(spectrum) == 2.5e307


@pytest.mark.parametrize("lower,upper,bins", [
    (True, 8.0, 2), (1.0, False, 2), ("1", 8.0, 2), (1.0, "8", 2),
    (0.0, 8.0, 2), (-1.0, 8.0, 2), (1.0, inf, 2), (float("nan"), 8.0, 2),
    (1.0, 1.0, 2), (2.0, 1.0, 2), (1.0, 8.0, True), (1.0, 8.0, 2.0),
    (1.0, 8.0, 1), (1.0, 8.0, MAX_OUTPUT_BINS+1), (1.0, 8.0, "81"),
    (10**1000, 10**1001, 2),
    (1.0, nextafter(1.0, inf), 2),
    (100.0, nextafter(100.0, inf), 2),
])
def test_builder_rejects_bad_or_collapsed_grids_before_returning(
    lower: Any, upper: Any, bins: Any,
) -> None:
    with pytest.raises(ValueError):
        build_fixed_window_centers(lower, upper, bins)


def test_builder_does_not_relax_its_outer_drift_budget_for_extreme_log_domain() -> None:
    with pytest.raises(ValueError, match="drift.*64-ULP"):
        build_fixed_window_centers(1e-300, 1e300, 81)


@pytest.mark.parametrize("lower,upper", [(0.0, 8.0), (1.0, inf), (2.0, 1.0), (True, 8.0)])
def test_metrics_reject_invalid_windows(lower: Any, upper: Any) -> None:
    with pytest.raises(ValueError):
        bin_average_fixed_window_metrics(_histogram(), lower, upper)


@pytest.mark.parametrize("changes", [
    {"particle": Particle.ELECTRON}, {"x_unit": Unit.MEV_PER_NUCLEON},
    {"axis_kind": SpectrumAxisKind.LINEAR_ENERGY_TRANSFER},
    {"quantity": SpectrumQuantity.INTEGRAL_FLUX},
    {"y_unit": Unit.DIFFERENTIAL_FLUENCE}, {"y": (True, 3.0, 5.0)},
])
def test_metrics_reject_mislabelled_or_boolean_ordinates(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        bin_average_fixed_window_metrics(replace(_histogram(), **changes), 1.0, 8.0)


def test_point_and_histogram_operators_cannot_be_interchanged() -> None:
    with pytest.raises(ValueError, match="bin_average"):
        bin_average_fixed_window_metrics(_point_source(), 1.0, 8.0)
    with pytest.raises(ValueError, match="point_sample"):
        point_source_trapezoid_integral(_histogram())
    with pytest.raises(ValueError, match="two samples"):
        point_source_trapezoid_integral(replace(_point_source(), x=(1.0,), y=(1.0,)))


def test_unrepresentable_integrals_fail_instead_of_emitting_infinity() -> None:
    with pytest.raises(ValueError, match="finite"):
        bin_average_fixed_window_metrics(_histogram(values=(1e308,)*3), 1.0, 8.0)
    with pytest.raises(ValueError, match="finite"):
        point_source_trapezoid_integral(replace(_point_source(), x=(1.0, 8.0), y=(1e308, 1e308)))
    assert isfinite(point_source_trapezoid_integral(_point_source()))
