"""Numerical controls for the optional periodic ERB integrator."""
import json
from math import exp, pi, tau

import numpy as np
import pytest

from radar.erb import refinement as ref
from radar.erb.field import ErbFieldLineSample
from radar.erb.model import OstErbModel
from radar.erb.orbit import sample_erb_orbit_grid, sample_erb_orbit_point
from radar.erb.ost_tables import load_ost_erb_appendix_a_tables
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS


def test_kepler_cells_use_elapsed_time_not_equal_angle():
    orbit = dict(perigee_km=500., apogee_km=39700., inclination_deg=63.4)
    grid = sample_erb_orbit_grid(**orbit, anomaly_samples=192, node_samples=2, true_anomaly=True)
    weights = np.array(grid.phase_weights)
    assert weights.sum() == pytest.approx(1., abs=1e-14)
    assert 0 < weights.min() == weights[0] < weights[96] == weights.max()
    radii = np.array([s.radius_km for s in grid.samples[:192]])
    # Kepler time average of 1/r equals 1/a. Equal angular weights would fail.
    assert weights @ (1. / radii) == pytest.approx(2. / (radii.min() + radii.max()), rel=3e-4)
    for j in (0, 3, 96, 191):
        assert grid.samples[j] == sample_erb_orbit_point(
            **orbit, raan_rad=0., true_anomaly_rad=j*tau/192,
        )
    orbit["apogee_km"] = 500.
    assert sample_erb_orbit_grid(**orbit) == sample_erb_orbit_grid(**orbit, true_anomaly=True)
    with pytest.raises(ValueError, match="exactly one"):
        sample_erb_orbit_point(**orbit, raan_rad=1., true_anomaly_rad=1., mean_anomaly_rad=1.)


def test_periodic_peak_probes_use_both_seams_without_repeating_points():
    seen = set()
    grid = np.zeros((16, 3))
    grid[0] = [1., 1., -np.inf]

    def evaluate(points):
        assert all(0 <= x < tau and 0 <= y < tau for x, y in points)
        assert len(set(points)) == len(points)
        assert not seen.intersection(points)
        seen.update(points)
        return np.array([[x+y, x-y, -np.inf] for x, y in points])

    ref.probe_periodic_peaks(grid, 4, 3, evaluate)
    assert (7*tau/8, 7*tau/8) in seen
    assert (0., 0.) not in seen
    assert len(seen) > 8
    for value in (0., -np.inf, -1.):
        ref.probe_periodic_peaks(np.full_like(grid, value), 4, 3, lambda _: pytest.fail())


def test_peak_search_can_cross_a_valley_to_a_narrow_offgrid_ridge():
    # A 5x5 patch (one initial cell in either direction) stays at the seed.
    grid = np.zeros((16 * 16, 1))
    grid[0] = 1.
    wide = (7 * tau / 32, 3 * tau / 32)
    nearby = (tau / 64, tau / 64)
    found = set()

    def evaluate(points):
        assert not found.intersection(points)
        found.update(points)
        return np.array([[{wide: 2., nearby: 3.}.get(xy, 0.)] for xy in points])

    ref.probe_periodic_peaks(grid, 16, 4, evaluate)
    assert wide in found and nearby in found
    assert grid.sum() == 1.


def _synthetic(monkeypatch, fn, *, valid=True, **kwargs):
    seen = set()

    def trace(points):
        for x, y in points:
            assert 0 <= x < tau and 0 <= y < tau
            assert (x, y) not in seen
            seen.add((x, y))
            yield ErbFieldLineSample(1+x, 1+y, 1., 1., valid)

    def flux(f, tables, fraction):
        a, b = fn(f.l_shell-1, f.b_over_b0-1)
        return (a,)*20, (b,)*20

    monkeypatch.setattr(ref, "_flux", flux)
    result = ref._refine(
        trace=trace, tables=load_ost_erb_appendix_a_tables(), fraction_max=0.25,
        anomaly_samples=2, node_samples=2, policy=ref.ErbRefinement(**kwargs),
    )
    assert len(result.samples) == len(seen) == int(dict(result.metadata)["adaptive_unique_points"])
    return result


def test_offgrid_peak_wraps_in_both_axes_without_biasing_mean(monkeypatch):
    def integrand(x, y):
        dx = (x+tau/16+pi) % tau - pi
        dy = (y-tau/32+pi) % tau - pi
        return 2., exp(-20*(dx**2 + dy**2))

    result = _synthetic(monkeypatch, integrand)
    meta = dict(result.metadata)
    assert meta["adaptive_stop"] == "two_stable_rounds"
    assert result.mean == pytest.approx((2.,)*20)
    assert result.peak == pytest.approx((1.,)*20)
    coords = json.loads(meta["adaptive_peak_M_Omega_rad_L_B_over_B0"])
    assert coords[0][:2] == pytest.approx((15*tau/16, tau/32))
    assert len(json.loads(meta["adaptive_rounds"])) >= 4


def test_discontinuous_time_window_conserves_area_under_local_splits(monkeypatch):
    # Single rectangular pulse with known measure, independent of RAAN.
    def pulse(x, y):
        return float(0.13*tau <= x < 0.41*tau), 1.

    result = _synthetic(monkeypatch, pulse, cells_per_round=64, max_rounds=9)
    # Uniform discovery estimates 2/8, not the physical area of 0.28.
    assert result.mean == pytest.approx((0.28,)*20, abs=0.003)
    assert result.peak == (1.,)*20


def test_budget_does_not_apply_partial_cell_or_claim_stability(monkeypatch):
    result = _synthetic(monkeypatch, lambda x, y: (3., 1.), max_points=64)
    assert len(result.samples) == 64
    assert result.mean == pytest.approx((3.,)*20)
    assert dict(result.metadata)["adaptive_stop"] == "point_limit"


def test_empty_support_is_not_certification(monkeypatch):
    result = _synthetic(monkeypatch, lambda x, y: (0., 0.), valid=False)
    assert dict(result.metadata)["adaptive_stop"] == "no_new_samples"
    assert result.mean == result.peak == (0.,)*20
    assert json.loads(dict(result.metadata)["adaptive_peak_M_Omega_rad_L_B_over_B0"]) == [None]*20


def test_peak_only_discovery_cannot_validate_zero_mean(monkeypatch):
    def narrow(x, y):
        return float(0.06*tau < x < 0.07*tau), 1.

    result = _synthetic(monkeypatch, narrow, max_rounds=3)
    meta = dict(result.metadata)
    assert result.mean == (0.,)*20  # never give an isolated peak a time weight
    assert meta["adaptive_stop"] == "round_limit"
    assert json.loads(meta["adaptive_rounds"])[-1]["unrepresented_mean_channels"] == list(range(20))


def test_strict_support_zeros_and_invalid_traces_are_not_extrapolated():
    tables = load_ost_erb_appendix_a_tables()
    for field in (ErbFieldLineSample(100., 1., 1., 1., True),
                  ErbFieldLineSample(1.5, 1., 1., 1., False)):
        assert ref._flux(field, tables, 0.5) == ((0.,)*20, (0.,)*20)
    changes = ref._relative(np.array([1., 0., 3.]), np.array([0., 0., 3.]))
    assert ref._numbers(changes) == [None, 0., 1.]


@pytest.mark.parametrize("kwargs", [
    {"max_points": 63}, {"max_rounds": 25}, {"max_rounds": True},
    {"workers": 0}, {"cells_per_round": 1.5},
])
def test_reject_invalid_resource_limits(kwargs):
    with pytest.raises(ValueError):
        ref.ErbRefinement(**kwargs).validate_seed(2, 2)


def test_heo_has_a_supported_proton_peak_between_the_original_time_nodes():
    """Regression at a measured v3 point, not an external validation of the flux."""
    heo, = (s for s in STAGE4_REFERENCE_SCENARIOS if s.name == "HEO")
    model = OstErbModel()
    field = ref._trace_point(
        (tau * 95 / 96, tau * 65 / 72), orbit=heo.orbit, coefficients=model._igrf_coefficients(),
    )
    table = model._tables().proton_min
    assert field.valid and field.method == "igrf_rk4_minimum_b"
    assert field.l_shell == pytest.approx(1.40164845, abs=1.e-6)
    assert table.interpolation_support(
        l_shell=field.l_shell, b_over_b0=field.b_over_b0,
    ).fully_supported
    index = table.energies_mev.index(125.)
    for solar in (0., 0.5, 1.):
        _, peak = ref._flux(field, model._tables(), solar)
        assert peak[index] == pytest.approx(49.8159118116, rel=1e-6)


def test_heo_electron_peak_has_independent_linear_lagrange_witness():
    """6.5 MeV: one nonzero entry among the nine selected Appendix A nodes.

    Check the chosen zero-node convention, not its normative applicability.
    """
    heo, = (s for s in STAGE4_REFERENCE_SCENARIOS if s.name == "HEO")
    model = OstErbModel()
    field = ref._trace_point(
        (tau * 351.62841796875 / 360, tau * 350.830078125 / 360),
        orbit=heo.orbit, coefficients=model._igrf_coefficients(),
    )
    l_shell, b = field.l_shell, field.b_over_b0
    table = model._tables().electron_max
    assert 2.75 < l_shell < 3 and 3.466 < b < 8.666
    assert table.energies_mev[-1] == 6.5
    # L=3 contributes 67.1 at B/B0=3.466; the other two shells contribute zero.
    along_b = 67.1 * (b-8.666)*(b-13.865) / ((3.466-8.666)*(3.466-13.865))
    expected = along_b * (l_shell-2.75)*(l_shell-3.5) / ((3.-2.75)*(3.-3.5))
    assert expected == pytest.approx(0.170157287, rel=1e-6)
    assert table.vector(l_shell=l_shell, b_over_b0=b)[-1] == pytest.approx(expected, rel=1e-12)
