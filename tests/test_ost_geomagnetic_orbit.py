import math

import pytest

from radar.core.project import OrbitConfig
from radar.core.types import OrbitType
from radar.geomagnetic.ost import EARTH_RADIUS_KM
from radar.geomagnetic.ost_orbit import _solve_kepler_elliptic, sample_ost_orbit


def test_d1_high_eccentricity_does_not_return_last_divergent_newton_iterate() -> None:
    # M2 regression: the old solver returned E = 3229.52 rad, altitude 673.99 km.
    orbit = OrbitConfig(OrbitType.ELLIPTIC, 500.0, 504100.0, 63.4)
    sample = sample_ost_orbit(orbit, min_days=0.1, min_orbits=1, steps_per_orbit=120).samples[5]
    assert sample.altitude_km == pytest.approx(149563.85, abs=0.01)


@pytest.mark.parametrize("ecc", [0.0, 0.74, 0.9734365480192615, 0.99999])
def test_kepler_solution_satisfies_d1_over_entire_revolution(ecc: float) -> None:
    for k in range(-120, 241):
        mean = k * (math.tau / 120)
        anomaly = _solve_kepler_elliptic(mean, ecc)
        assert 0.0 <= anomaly <= math.tau
        assert abs(anomaly - ecc * math.sin(anomaly) - mean % math.tau) < 1e-13


def test_sample_ost_orbit_equatorial_circular_trace() -> None:
    trace = sample_ost_orbit(
        OrbitConfig.circular(altitude_km=500.0, inclination_deg=0.0),
        min_days=0.3,
        steps_per_orbit=12,
    )

    assert len(trace.samples) >= 4
    assert trace.eccentricity == pytest.approx(0.0)
    assert all(altitude == pytest.approx(500.0) for altitude in trace.altitudes_km())
    assert all(latitude == pytest.approx(0.0) for latitude in trace.latitudes_deg())
    assert all(0.0 <= longitude < 360.0 for longitude in trace.longitudes_deg())


def test_sample_ost_orbit_uses_raan_for_initial_longitude() -> None:
    trace = sample_ost_orbit(
        OrbitConfig.circular(altitude_km=500.0, inclination_deg=0.0),
        raan_deg=30.0,
        min_days=0.1,
        steps_per_orbit=12,
    )

    assert trace.samples[0].longitude_deg == pytest.approx(30.0)


def test_sample_ost_orbit_polar_circular_latitude_extrema() -> None:
    trace = sample_ost_orbit(
        OrbitConfig.circular(altitude_km=500.0, inclination_deg=90.0),
        min_days=0.1,
        steps_per_orbit=4,
    )

    latitudes = trace.latitudes_deg()

    assert max(latitudes) == pytest.approx(90.0, abs=0.2)
    assert min(latitudes) == pytest.approx(-90.0, abs=0.2)


def test_sample_ost_orbit_elliptic_altitude_range() -> None:
    trace = sample_ost_orbit(
        OrbitConfig(
            orbit_type=OrbitType.ELLIPTIC,
            perigee_altitude_km=500.0,
            apogee_altitude_km=1500.0,
            inclination_deg=63.4,
        ),
        min_days=0.2,
        steps_per_orbit=60,
    )

    assert min(trace.altitudes_km()) == pytest.approx(500.0, abs=1.0)
    assert max(trace.altitudes_km()) == pytest.approx(1500.0, abs=1.0)


def test_sample_ost_orbit_window_is_bounded_independently_of_perigee_drift() -> None:
    trace = sample_ost_orbit(
        OrbitConfig(
            orbit_type=OrbitType.ELLIPTIC,
            perigee_altitude_km=500.0,
            apogee_altitude_km=1500.0,
            inclination_deg=63.4,
        ),
        min_days=0.1,
        steps_per_orbit=60,
    )

    assert trace.window_s >= 0.1 * 86400.0
    assert trace.perigee_precession_rad_s != pytest.approx(0.0)
    assert trace.requested_window_s == pytest.approx(10 * trace.orbital_period_s)
    assert len(trace.samples) == 600
    assert trace.window_s == len(trace.samples) * trace.step_s


def test_sample_ost_orbit_rejects_bad_sampling_inputs() -> None:
    orbit = OrbitConfig.circular(altitude_km=500.0, inclination_deg=0.0)

    with pytest.raises(ValueError, match="steps per orbit"):
        sample_ost_orbit(orbit, steps_per_orbit=3)

    with pytest.raises(ValueError, match="maximum sample count"):
        sample_ost_orbit(orbit, max_samples=3)

    with pytest.raises(ValueError, match="minimum window"):
        sample_ost_orbit(orbit, min_days=0.0)


def test_sample_ost_orbit_uses_ost_earth_radius() -> None:
    trace = sample_ost_orbit(
        OrbitConfig.circular(altitude_km=500.0, inclination_deg=0.0),
        min_days=0.1,
        steps_per_orbit=12,
    )

    assert trace.samples[0].radius_km == pytest.approx(EARTH_RADIUS_KM + 500.0)
