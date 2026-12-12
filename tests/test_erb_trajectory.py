"""Time midpoint and terrestrial frame contract for the ERB trajectory."""

from dataclasses import replace
import math

import pytest

from radar.core.project import OrbitConfig
from radar.core.types import AssessmentMode, OrbitType, RadiationProductKind, SpectrumCompleteness
from radar.erb import (
    ErbFieldLineSample, ErbModelInput, ErbRefinement, ErbTimeTrack, OstErbModel,
    recommended_erb_steps, trajectory,
)
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.model import OST_ERB_ORBIT_TRAJECTORY_REASON, OST_ERB_TRACK_WINDOW_REASON
from radar.erb.trajectory import sample_erb_trajectory
from radar.geomagnetic.ost_orbit import sample_ost_orbit
from radar.pipelines.erb import calculate_erb_pipeline
from scripts.check_erb_sampling import SCENARIOS, build_stage4_reference_config

LEO = OrbitConfig.circular(400.0, 51.6)
GEO = OrbitConfig.circular(35786.0, 0.0)
HEO = OrbitConfig(OrbitType.ELLIPTIC, 500.0, 39700.0, 63.4, 270.0)


def test_time_track_is_explicit_and_does_not_change_ensemble_defaults() -> None:
    default = OstErbModel()
    assert default.trajectory is None
    track = ErbTimeTrack(-75)
    assert track.initial_longitude_deg == 285
    assert [recommended_erb_steps(o) for o in (LEO, GEO, HEO)] == [92, 572, 360]
    assert track.resolution(HEO) == 360
    model = replace(default, trajectory=track)
    assert model.version == default.version + "_track_v1"
    assert replace(model) == model
    assert replace(model, trajectory=None) == default
    for opts in ({"refinement": ErbRefinement()}, {"anomaly_samples": 96}, {"node_samples": 72}):
        with pytest.raises(ValueError, match="ensemble"):
            replace(model, **opts)
    with pytest.raises(ValueError, match="ErbTimeTrack"):
        replace(model, trajectory=True)
    for bad in (False, None, math.inf, math.nan):
        with pytest.raises(ValueError, match="longitude"):
            ErbTimeTrack(bad)
    for bad in (True, 1, 0, 2.5):
        with pytest.raises(ValueError, match="steps"):
            ErbTimeTrack(0, bad)


def test_model_tracks_known_terms_and_time_weights_at_same_instant(monkeypatch) -> None:
    config = build_stage4_reference_config(SCENARIOS["HEO"], AssessmentMode.CUMULATIVE)
    model = OstErbModel(trajectory=ErbTimeTrack(-75, 2))
    expected = sample_erb_trajectory(config.orbit, steps_per_orbit=2, initial_longitude_deg=285)

    def field(samples, coefficients):
        assert samples == expected
        # Both, MIN only, neither and failed tracing, five of each.
        return (
            ErbFieldLineSample(2, 1, 1, 1, True),
            ErbFieldLineSample(1.3, 1.56, 1.56, 1, True),
            ErbFieldLineSample(12, 1, 1, 1, True),
            ErbFieldLineSample(0, 0, 0, 0, False),
        ) * 5

    monkeypatch.setattr("radar.erb.model.ost_l_shell_b_over_b0_for_orbit", field)
    result = model.calculate(ErbModelInput(config))
    md = dict(result.method_metadata)
    assert md["appendix_e_averaging"] == "equal_time_midpoints"
    assert md["track_initial_node_longitude_deg"] == "285.0"
    assert md["track_steps_per_orbit"] == "2"
    assert md["track_orbits"] == "10"
    assert "node_samples" not in md and "anomaly_samples" not in md
    assert md["proton_invalid_samples"] == "5"
    assert md["orbit_sampling_convergence_release_eligible"] == "false"
    for spectrum in result.spectra:
        assert spectrum.completeness is SpectrumCompleteness.INCOMPLETE
        assert OST_ERB_ORBIT_TRAJECTORY_REASON not in spectrum.incomplete_reasons
        assert OST_ERB_TRACK_WINDOW_REASON in spectrum.incomplete_reasons
        params = dict(spectrum.transformation_chain[0].parameters)
        assert all(params[k] == v for k, v in md.items() if k.startswith("track_"))
        assert sum(int(params[f"track_{s}_intervals"]) for s in ("full", "partial", "missing")) == 20
    mean, peak, fluence = result.spectra[:3]
    for spectrum, counts in ((mean, (5, 5, 10)), (peak, (10, 0, 10)), (fluence, (5, 5, 10))):
        params = dict(spectrum.transformation_chain[0].parameters)
        assert tuple(int(params[f"track_{s}_intervals"]) for s in ("full", "partial", "missing")) == counts
    tables = model._tables()
    low = tables.proton_min.bounded_vector(l_shell=2, b_over_b0=1)
    high = tables.proton_max.bounded_vector(l_shell=2, b_over_b0=1)
    single = tables.proton_min.bounded_vector(l_shell=1.3, b_over_b0=1.56)
    assert low and high and single
    f = float(md["solar_fraction_max"])
    expected_mean = [((a + c) * (1 - f) + b * f) / 4 for a, b, c in zip(low, high, single)]
    assert mean.y == pytest.approx(expected_mean)
    assert peak.y == tuple(map(max, low, single))
    assert peak.mission_duration_s is None
    seconds = config.mission.lifetime_years * ERB_SECONDS_PER_YEAR
    assert fluence.y == pytest.approx([v * seconds for v in expected_mean])


@pytest.mark.parametrize(("mode", "kind"), [
    (AssessmentMode.PEAK, RadiationProductKind.MAXIMUM_FLUX),
    (AssessmentMode.CUMULATIVE, RadiationProductKind.MISSION_FLUENCE),
])
def test_time_track_survives_transport_but_does_not_authorize_release(mode, kind) -> None:
    config = build_stage4_reference_config(SCENARIOS["GEO"], mode)
    model = OstErbModel(trajectory=ErbTimeTrack(initial_longitude_deg=0, steps_per_orbit=4))
    result = calculate_erb_pipeline(config=config, erb_model=model)
    assert len(result.shielded_products) == 10
    for product in result.shielded_products:
        assert product.kind is kind
        assert product.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
        params = dict(product.spectrum.transformation_chain[0].parameters)
        assert params["track_full_intervals"] == "40"
        assert params["track_steps_per_orbit"] == "4"
        assert params["appendix_e_support"] == "covered"
    with pytest.raises(ValueError, match="incomplete"):
        result.production_release_products()


@pytest.mark.parametrize("orbit", [LEO, GEO, HEO])
@pytest.mark.parametrize("steps, orbits", [(2, 1), (17, 3), (100, 10)])
def test_trajectory_uses_odd_half_steps_in_one_continuous_window(
    orbit: OrbitConfig, steps: int, orbits: int,
) -> None:
    points = sample_erb_trajectory(orbit, steps_per_orbit=steps, orbits=orbits)
    trace = sample_ost_orbit(
        orbit, steps_per_orbit=2 * steps, min_orbits=orbits, min_days=0.01,
    )
    assert len(points) == steps * orbits
    for point, expected in zip(points, trace.samples[1::2], strict=True):
        assert point.radius_km == expected.radius_km
        assert point.theta_rad == pytest.approx(math.pi / 2 - math.radians(expected.latitude_deg))
        assert point.longitude_rad == pytest.approx(math.radians(expected.longitude_deg))


def test_equatorial_longitudes_include_earth_rotation_and_secular_drift() -> None:
    # At i=e=0 the printed node and perigee drifts combine to +C/a² per turn.
    radius = 6371.2 + GEO.apogee_altitude_km
    period = math.tau * math.sqrt(radius**3 / 398600.4418)
    drift = math.tau + 4.1378e5 / radius**2 - 7.2921159e-5 * period
    points = sample_erb_trajectory(GEO, steps_per_orbit=13, initial_longitude_deg=-75.0)
    assert len(points) == 130
    for index, point in enumerate(points):
        phase = (index + 0.5) / 13
        expected = (math.radians(-75.0) + drift * phase) % math.tau
        assert point.longitude_rad == pytest.approx(expected, rel=0, abs=1e-12)
        assert point.theta_rad == pytest.approx(math.pi / 2)


def test_initial_longitude_rotates_the_node_not_the_satellite_phase() -> None:
    points = sample_erb_trajectory(HEO, steps_per_orbit=15, orbits=2)
    rotated = sample_erb_trajectory(HEO, steps_per_orbit=15, orbits=2, initial_longitude_deg=420.0)
    for a, b in zip(points, rotated, strict=True):
        assert a.radius_km == b.radius_km
        assert a.theta_rad == b.theta_rad
        assert (b.longitude_rad - a.longitude_rad) % math.tau == pytest.approx(math.pi / 3)


@pytest.mark.parametrize("steps", [True, -1, 0, 1, 2.5])
def test_reject_invalid_resolution(steps: int) -> None:
    with pytest.raises(ValueError, match="steps per orbit"):
        sample_erb_trajectory(LEO, steps_per_orbit=steps)


@pytest.mark.parametrize("orbits", [True, -1, 0, 1.5])
def test_reject_invalid_revolution_count(orbits: int) -> None:
    with pytest.raises(ValueError, match="orbit count"):
        sample_erb_trajectory(LEO, steps_per_orbit=4, orbits=orbits)


@pytest.mark.parametrize("longitude", [True, math.nan, math.inf, "3"])
def test_reject_invalid_longitude(longitude: float) -> None:
    with pytest.raises(ValueError, match="longitude"):
        sample_erb_trajectory(LEO, steps_per_orbit=4, initial_longitude_deg=longitude)


def test_doubled_grid_preserves_ost_budget() -> None:
    with pytest.raises(ValueError, match="budget"):
        sample_erb_trajectory(LEO, steps_per_orbit=20_001)


@pytest.mark.parametrize("fault", ["shift", "extra", "window", "midpoint"])
def test_reject_invalid_actual_time_grid(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    trace = sample_ost_orbit(
        LEO, steps_per_orbit=8, min_days=0.01, min_orbits=1,
        start_sample_index=int(fault == "shift"),
    )
    if fault == "extra":
        trace = replace(trace, sampling_policy="fixture", samples=trace.samples * 2)
    elif fault == "window":
        trace = replace(trace, window_s=trace.window_s + 1.0)
    elif fault == "midpoint":
        points = list(trace.samples)
        points[3] = replace(points[3], time_s=points[3].time_s + 1.0)
        trace = replace(trace, sampling_policy="fixture", samples=tuple(points))
    monkeypatch.setattr(trajectory, "sample_ost_orbit", lambda *args, **kwargs: trace)
    with pytest.raises(ValueError, match="OST trace"):
        sample_erb_trajectory(LEO, steps_per_orbit=4, orbits=1)
