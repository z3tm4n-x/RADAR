"""Adjacent annual-lag guard nodes retain the existing finite power-law measure."""
from __future__ import annotations

from decimal import Decimal, localcontext
from math import inf, isfinite, log, nextafter

import pytest

from radar.core.spectrum_ops import integrate_differential_spectrum_finite_upper_bound
from radar.core.types import AssessmentMode, SpectrumCompleteness, SpectrumQuantity
from radar.gcr.lag_boundaries import (
    augment_energy_grid_with_lag_boundaries,
    find_ost_lag_boundaries,
)
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.gcr.parameters import get_ost_gcr_ion_parameters
from radar.gcr.penetration import (
    apply_gcr_penetration_to_products,
    gcr_rigidity_grid_for_products,
)
from radar.geomagnetic.ost_penetration import build_ost_penetration_function_for_orbit
from radar.geomagnetic.penetration import PenetrationFunction
from radar.geomagnetic.rigidity import RigidityGrid
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS,
    build_stage4_reference_config,
)


def _decimal_integral(x0: float, x1: float, y0: float, y1: float) -> float:
    """Independent 100-digit antiderivative of y=y0*(x/x0)**p."""
    with localcontext() as context:
        context.prec = 100
        a, b, c, d = (Decimal.from_float(value) for value in (x0, x1, y0, y1))
        ratio = b / a
        p_plus_one = (d / c).ln() / ratio.ln() + 1
        if p_plus_one == 0:
            return float(c * a * ratio.ln())
        return float(c * a * (ratio**p_plus_one - 1) / p_plus_one)


@pytest.mark.parametrize("x0,x1,y0,y1", [
    (28.263817482602366, 28.26381748260237, 2.0, 7.0),
    (27.01301905101211, 27.013019051012115, 7.0, 2.0),
    (28.263817482602366, 28.26381748260237, 2.0, 2.0),
    (1.0, nextafter(1.0, inf), 1.0, 1.0 / nextafter(1.0, inf)),
    (1.0, 2.0, 1.0e-300, 1.0e300),
    (1.0, 2.0, 1.0e300, 1.0e-300),
    (20.0, 21.0, 1.0e-200, 1.0e200),
    (20.0, 21.0, 1.0e200, 1.0e-200),
])
def test_finite_power_law_agrees_with_independent_decimal_antiderivative(
    x0: float, x1: float, y0: float, y1: float,
) -> None:
    actual = integrate_differential_spectrum_finite_upper_bound(
        energies=(x0, x1), differential_values=(y0, y1), upper_energy_bound=x1,
    )
    expected = _decimal_integral(x0, x1, y0, y1)
    assert isfinite(actual[0]) and actual[0] > 0.0
    assert actual[0] == pytest.approx(expected, rel=3e-14, abs=0.0)
    assert actual[1] == 0.0  # No invented tail beyond the explicit finite endpoint.


def test_narrow_jump_is_not_replaced_with_a_trapezoid_or_a_zero_cell() -> None:
    x0, x1 = 28.263817482602366, 28.26381748260237
    result = integrate_differential_spectrum_finite_upper_bound(
        energies=(x0, x1), differential_values=(2.0, 7.0), upper_energy_bound=x1,
    )[0]
    trapezoid = 4.5 * (x1 - x0)
    assert abs(result / trapezoid - 1.0) > .1


@pytest.mark.parametrize("x0,x1,y0,y1", [
    pytest.param(1e300, 2e300, 4e-323, 3.5e-323, id="nonzero-subnormal-value-factor"),
    pytest.param(1e-308, 1.000000001e-308, 1e300, 2e300, id="nonzero-subnormal-energy-h"),
    pytest.param(1e290, 1e300, 1e-323, 5e-324, id="zero-value-factor"),
    pytest.param(1e307, 1e308, 1e-308, 1e-308, id="infinite-energy-h"),
])
def test_representable_power_law_area_survives_extreme_intermediate_scaling(
    x0: float, x1: float, y0: float, y1: float,
) -> None:
    # These are floating-point stress cases, not physical radiation inputs.
    # Nonzero subnormal intermediates previously passed the zero/inf check,
    # producing -6.73% and -5e-10 relative errors in the first two cases.
    expected = _decimal_integral(x0, x1, y0, y1)
    actual = integrate_differential_spectrum_finite_upper_bound(
        energies=(x0, x1), differential_values=(y0, y1), upper_energy_bound=x1,
    )
    assert 0.0 < actual[0] < inf
    # The log-domain fallback rounds several logs of extreme magnitudes; this
    # checks double precision rather than demanding Decimal-level accuracy.
    assert actual[0] == pytest.approx(expected, rel=2e-13, abs=0.0)
    assert actual[1] == 0.0


def test_unrepresentably_small_final_area_remains_zero() -> None:
    x1 = nextafter(1.0, inf)
    expected = _decimal_integral(1.0, x1, 1e-320, 2e-320)
    assert expected == 0.0
    assert integrate_differential_spectrum_finite_upper_bound(
        energies=(1.0, x1), differential_values=(1e-320, 2e-320), upper_energy_bound=x1,
    ) == (0.0, 0.0)


@pytest.mark.parametrize("x0,x1,y0,y1", [
    (1.0, 2.0, 4.0, 1.0),
    (20.0, 30.0, 0.03, 0.05),
    (100.0, 1000.0, 2.0e-8, 3.0e-12),
    (20.0, 40.0, 0.1, 0.05),
    (20.0, 40.0, 0.0, 0.05),
    (20.0, 40.0, 0.0, 0.0),
])
def test_ordinary_cells_preserve_historical_arithmetic_exactly(
    x0: float, x1: float, y0: float, y1: float,
) -> None:
    if y0 > 0.0 and y1 > 0.0:
        exponent = -log(y1 / y0) / log(x1 / x0)
        expected = (
            y0 * x0 * log(x1 / x0) if abs(exponent - 1.0) < 1e-8 else
            y0 * x0**exponent * (x1**(1.0-exponent) - x0**(1.0-exponent))
            / (1.0-exponent)
        )
    else:
        expected = .5 * (y0 + y1) * (x1 - x0)
    assert integrate_differential_spectrum_finite_upper_bound(
        energies=(x0, x1), differential_values=(y0, y1), upper_energy_bound=x1,
    ) == (expected, 0.0)


@pytest.mark.parametrize("symbol", ["Fe", "Mn"])
def test_real_annual_guard_source_to_small_orbit_regenerates_finite_integrals(
    symbol: str,
) -> None:
    # A bounded smoke test, deliberately not the 16-day production orbit or a
    # physical/convergence qualification. The unchanged missing-roster and
    # truncated-domain reasons must survive every product transformation.
    config = build_stage4_reference_config(STAGE4_REFERENCE_SCENARIOS[1], AssessmentMode.PEAK)
    solar = build_calculation_solar_activity(config)
    search = find_ost_lag_boundaries(
        solar_activity=solar,
        literal_mass_to_charge=get_ost_gcr_ion_parameters()[symbol].mass_to_charge,
        energy_bounds_mev_per_nucleon=(20.0, 35.0), mission_month_indices=(59,),
    )
    assert len(search.boundaries) == 1 and search.boundaries[0].adjacent_energy_floats
    grid = augment_energy_grid_with_lag_boundaries((20.0, 25.0, 30.0, 35.0), search)
    result = OstGcrModel(
        energy_grid_mev_per_nucleon=grid, symbols=(symbol,), solar_activity=solar,
    ).calculate(GcrModelInput(config.mission, solar))
    rigidities = gcr_rigidity_grid_for_products(result.products)
    assert all(a < b for a, b in zip(rigidities.values_gv, rigidities.values_gv[1:]))
    penetration = build_ost_penetration_function_for_orbit(
        config.orbit, rigidity_grid=rigidities, min_days=.01,
        min_orbits=1, steps_per_orbit=8, kp=3, apply_disturbance=True,
    )
    output = apply_gcr_penetration_to_products(products=result.products, penetration=penetration)
    assert len(result.products) == len(output) == 6
    assert dict(penetration.parameters)["orbit_sample_count"] == "8"
    assert penetration.kp == 3 and penetration.incomplete_reasons
    for source, transformed in zip(result.products, output, strict=True):
        before, after = source.spectrum, transformed.spectrum
        assert before.x == after.x == grid
        assert (after.quantity, after.x_unit, after.y_unit, after.assessment_mode,
                after.temporal_basis, after.mission_duration_s) == (
                    before.quantity, before.x_unit, before.y_unit, before.assessment_mode,
                    before.temporal_basis, before.mission_duration_s,
                )
        assert after.completeness is SpectrumCompleteness.INCOMPLETE
        assert set(before.incomplete_reasons).issubset(after.incomplete_reasons)
        assert all(isfinite(value) and value >= 0.0 for value in after.y)
    for differential, integral in zip(output[::2], output[1::2], strict=True):
        expected = integrate_differential_spectrum_finite_upper_bound(
            energies=grid, differential_values=differential.spectrum.y, upper_energy_bound=35.0,
        )
        assert integral.spectrum.y == expected
        assert all(a >= b for a, b in zip(expected, expected[1:]))
    assert {product.spectrum.quantity for product in output} == {
        SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX, SpectrumQuantity.MEAN_INTEGRAL_FLUX,
        SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX, SpectrumQuantity.MAXIMUM_INTEGRAL_FLUX,
        SpectrumQuantity.DIFFERENTIAL_FLUENCE, SpectrumQuantity.INTEGRAL_FLUENCE,
    }


def test_penetration_interpolation_preserves_adjacent_rigidity_nodes() -> None:
    left = 1.5
    middle = nextafter(left, inf)
    right = nextafter(middle, inf)
    penetration = PenetrationFunction(
        RigidityGrid((left, right)), (0.25, 0.75), "adjacent-grid-smoke",
    )
    assert penetration.value_at(left) == 0.25
    assert penetration.value_at(middle) == 0.5
    assert penetration.value_at(right) == 0.75


def _historical_penetration_value(penetration: PenetrationFunction, rigidity: float) -> float:
    grid = penetration.rigidity_grid.values_gv
    if rigidity <= grid[0]:
        return penetration.values[0]
    if rigidity >= grid[-1]:
        return penetration.values[-1]
    for index in range(1, len(grid)):
        if rigidity <= grid[index]:
            fraction = (rigidity - grid[index-1]) / (grid[index] - grid[index-1])
            return penetration.values[index-1] + fraction * (
                penetration.values[index] - penetration.values[index-1]
            )
    raise AssertionError("Expected an enclosing interpolation interval.")


@pytest.mark.parametrize("grid", [
    (1.0,),
    (1.0, 2.0, 3.0, 4.0),
    (1.5, nextafter(1.5, inf), nextafter(nextafter(1.5, inf), inf), 2.0),
    tuple(10**(-3.0 + index / 20) for index in range(161)),
])
def test_bisection_retains_old_interpolation_bits_at_all_knots_and_interior_points(
    grid: tuple[float, ...],
) -> None:
    penetration = PenetrationFunction(
        RigidityGrid(grid), tuple((.7, .1, .9, .3)[i % 4] for i in range(len(grid))),
        "historical-interpolation-parity",
    )
    probes = (grid[0] / 2, *grid, grid[-1] * 2, *(
        a + fraction * (b-a)
        for a, b in zip(grid, grid[1:]) for fraction in (.1, .5, .9)
    ))
    for rigidity in probes:
        assert penetration.value_at(rigidity) == _historical_penetration_value(
            penetration, rigidity,
        )


def test_bisection_does_not_replace_exact_interior_knot_arithmetic_with_stored_value() -> None:
    penetration = PenetrationFunction(RigidityGrid((1.0, 2.0, 3.0)), (.7, .1, .9), "knots")
    historical = .7 + 1.0 * (.1 - .7)
    assert historical != .1
    assert penetration.value_at(2.0) == historical
