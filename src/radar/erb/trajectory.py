"""Time-ordered ERB samples for the OST Appendix E.1 orbit average."""

from __future__ import annotations

import math

from radar.core.project import OrbitConfig, finite_project_number
from radar.erb.orbit import ErbOrbitSample
from radar.geomagnetic.ost_orbit import SECONDS_PER_DAY, sample_ost_orbit


def sample_erb_trajectory(
    orbit: OrbitConfig,
    *,
    steps_per_orbit: int,
    orbits: int = 10,
    initial_longitude_deg: float = 0.0,
) -> tuple[ErbOrbitSample, ...]:
    """Sample exactly ``orbits`` consecutive revolutions at equal-time midpoints.

    At t=0 the satellite is at perigee and Earth's rotation phase is zero.
    ``initial_longitude_deg`` rotates the ascending node eastward from Greenwich
    at that instant (the OST sampler's RAAN). It offsets the entire ground
    track, not the orbital phase; in general it is *not* the longitude of
    the satellite at perigee or at the first returned midpoint.

    The OST sampler returns left endpoints. Its odd points at twice the
    resolution are the desired midpoints, including on eccentric orbits.
    The underlying sample budget therefore applies to twice the output size.
    """
    if (
        isinstance(steps_per_orbit, bool)
        or not isinstance(steps_per_orbit, int)
        or steps_per_orbit < 2
    ):
        raise ValueError("ERB steps per orbit must be an integer of at least 2.")
    longitude = finite_project_number(initial_longitude_deg, "ERB initial longitude")

    # The sampler requires a positive day floor and has no duration argument.
    # One second is shorter than any Earth orbit, so only min_orbits binds.
    trace = sample_ost_orbit(
        orbit,
        raan_deg=longitude % 360.0,
        min_days=1.0 / SECONDS_PER_DAY,
        min_orbits=orbits,
        steps_per_orbit=2 * steps_per_orbit,
    )
    count = orbits * steps_per_orbit
    duration_s = orbits * trace.orbital_period_s
    step_s = trace.orbital_period_s / steps_per_orbit
    if (
        len(trace.samples) != 2 * count
        or trace.start_time_s != 0.0
        or not math.isclose(trace.end_time_s, duration_s, rel_tol=1e-14)
        or not math.isclose(trace.window_s, duration_s, rel_tol=1e-14)
    ):
        raise ValueError("OST trace does not cover exactly the requested ERB orbit window.")

    samples = []
    for index in range(count):
        point = trace.samples[2 * index + 1]
        if point.time_s != (index + 0.5) * step_s:
            raise ValueError("OST trace does not give the requested ERB time midpoints.")
        samples.append(
            ErbOrbitSample(
                radius_km=point.radius_km,
                theta_rad=math.radians(90.0 - point.latitude_deg),
                longitude_rad=math.radians(point.longitude_deg),
            )
        )
    return tuple(samples)
