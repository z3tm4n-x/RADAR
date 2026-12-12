"""Time-ordered ERB samples for the OST Appendix E.1 orbit average."""

from __future__ import annotations

from dataclasses import dataclass
import math

from radar.core.project import OrbitConfig, finite_project_number
from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM
from radar.erb.orbit import ErbOrbitSample
from radar.geomagnetic.ost_orbit import SECONDS_PER_DAY, sample_ost_orbit

TRACK_ORBITS = 10


def recommended_erb_steps(orbit: OrbitConfig) -> int:
    """E.1 nominal resolution; use the semimajor axis for an eccentric orbit."""
    radius = EARTH_REFERENCE_RADIUS_KM
    altitude = (orbit.apogee_altitude_km + orbit.perigee_altitude_km) / 2
    return math.ceil(100 * (radius + altitude) / (radius + 1000))


def _validate_steps(steps: int) -> None:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError("ERB steps per orbit must be an integer of at least 2.")


@dataclass(frozen=True)
class ErbTimeTrack:
    """Opt into a ten-revolution E.1 window with an explicit initial node angle."""

    initial_longitude_deg: float
    steps_per_orbit: int | None = None

    def __post_init__(self) -> None:
        longitude = finite_project_number(self.initial_longitude_deg, "ERB initial longitude")
        object.__setattr__(self, "initial_longitude_deg", longitude % 360.0)
        if self.steps_per_orbit is not None:
            _validate_steps(self.steps_per_orbit)

    def resolution(self, orbit: OrbitConfig) -> int:
        return self.steps_per_orbit or recommended_erb_steps(orbit)

    def parameters(self, orbit: OrbitConfig) -> tuple[tuple[str, str], ...]:
        return (
            ("track_orbits", str(TRACK_ORBITS)),
            ("track_steps_per_orbit", str(self.resolution(orbit))),
            ("track_nominal_steps_per_orbit", str(recommended_erb_steps(orbit))),
            ("track_initial_node_longitude_deg", str(self.initial_longitude_deg)),
            ("track_origin", "perigee_at_t0_greenwich_phase_zero"),
            ("track_sampling", "ost_orbit_equal_time_midpoints"),
        )


def sample_erb_trajectory(
    orbit: OrbitConfig,
    *,
    steps_per_orbit: int,
    orbits: int = TRACK_ORBITS,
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
    _validate_steps(steps_per_orbit)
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
