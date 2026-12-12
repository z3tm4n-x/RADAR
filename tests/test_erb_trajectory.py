"""Time midpoint and terrestrial frame contract for the ERB trajectory."""

from dataclasses import replace
import math

import pytest

from radar.core.project import OrbitConfig
from radar.core.types import OrbitType
from radar.erb import trajectory
from radar.erb.trajectory import sample_erb_trajectory
from radar.geomagnetic.ost_orbit import sample_ost_orbit

LEO = OrbitConfig.circular(400.0, 51.6)
GEO = OrbitConfig.circular(35786.0, 0.0)
HEO = OrbitConfig(OrbitType.ELLIPTIC, 500.0, 39700.0, 63.4, 270.0)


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
