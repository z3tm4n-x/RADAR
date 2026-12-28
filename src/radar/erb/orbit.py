"""Orbit sampling utilities for Earth radiation belt models."""

from __future__ import annotations

from dataclasses import dataclass
from math import (
    acos,
    atan2,
    cos,
    isfinite,
    pi,
    radians,
    sin,
    sqrt,
)

from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM


@dataclass(frozen=True)
class ErbOrbitSample:
    """One spherical geocentric orbit sample."""

    radius_km: float
    theta_rad: float
    longitude_rad: float

    def __post_init__(self) -> None:
        if not isfinite(self.radius_km):
            msg = "ERB orbit sample radius must be finite."
            raise ValueError(msg)

        if self.radius_km <= 0.0:
            msg = "ERB orbit sample radius must be positive."
            raise ValueError(msg)

        if not isfinite(self.theta_rad):
            msg = "ERB orbit sample colatitude must be finite."
            raise ValueError(msg)

        if not 0.0 <= self.theta_rad <= pi:
            msg = "ERB orbit sample colatitude must be in the range 0..pi."
            raise ValueError(msg)

        if not isfinite(self.longitude_rad):
            msg = "ERB orbit sample longitude must be finite."
            raise ValueError(msg)


@dataclass(frozen=True)
class ErbOrbitGrid:
    """Deterministic grid of orbit samples."""

    samples: tuple[ErbOrbitSample, ...]
    # Fractions of one revolution in anomaly order, repeated at each node.
    # Empty denotes the original equally weighted mean-anomaly samples.
    phase_weights: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.samples:
            msg = "ERB orbit grid must contain at least one sample."
            raise ValueError(msg)


def _orbit_geometry(
    *,
    perigee_km: float,
    apogee_km: float,
    inclination_deg: float,
    argument_of_perigee_deg: float,
) -> _OrbitGeometry:
    if not isfinite(perigee_km) or not isfinite(apogee_km):
        msg = "ERB orbit perigee and apogee must be finite."
        raise ValueError(msg)

    if perigee_km < 0.0 or apogee_km < 0.0:
        msg = "ERB orbit perigee and apogee altitudes must be non-negative."
        raise ValueError(msg)

    if apogee_km < perigee_km:
        msg = "ERB orbit apogee must not be below perigee."
        raise ValueError(msg)

    if not isfinite(inclination_deg):
        msg = "ERB orbit inclination must be finite."
        raise ValueError(msg)

    if not 0.0 <= inclination_deg <= 180.0:
        msg = "ERB orbit inclination must be in the range 0..180 degrees."
        raise ValueError(msg)

    if not isfinite(argument_of_perigee_deg):
        msg = "ERB orbit argument of perigee must be finite."
        raise ValueError(msg)

    perigee_radius = EARTH_REFERENCE_RADIUS_KM + perigee_km
    apogee_radius = EARTH_REFERENCE_RADIUS_KM + apogee_km
    return _OrbitGeometry(
        inclination=radians(inclination_deg),
        argument_of_perigee=radians(argument_of_perigee_deg),
        semimajor_axis=0.5 * (perigee_radius + apogee_radius),
        eccentricity=(apogee_radius - perigee_radius) / (apogee_radius + perigee_radius),
    )


def _solve_kepler(mean_anomaly_rad: float, eccentricity: float) -> float:
    eccentric_anomaly = mean_anomaly_rad

    for _ in range(12):
        denominator = 1.0 - eccentricity * cos(eccentric_anomaly)
        eccentric_anomaly -= (
            eccentric_anomaly
            - eccentricity * sin(eccentric_anomaly)
            - mean_anomaly_rad
        ) / denominator

    return eccentric_anomaly


@dataclass(frozen=True)
class _OrbitGeometry:
    inclination: float
    argument_of_perigee: float
    semimajor_axis: float
    eccentricity: float

    def mean_at_true(self, angle: float) -> float:
        """Kepler M = E - e sin E, with the correct quadrant at both apsides."""
        e = self.eccentricity
        eccentric = atan2(sqrt(1.0 - e * e) * sin(angle), e + cos(angle))
        return (eccentric - e * sin(eccentric)) % (2 * pi)

    def phase(self, mean_anomaly: float) -> _OrbitPhase:
        """Kepler solution and latitude are independent of node longitude."""
        eccentricity = self.eccentricity
        eccentric_anomaly = _solve_kepler(mean_anomaly, eccentricity)
        true_anomaly = atan2(
            sqrt(1.0 - eccentricity * eccentricity) * sin(eccentric_anomaly),
            cos(eccentric_anomaly) - eccentricity,
        )
        radius = self.semimajor_axis * (1.0 - eccentricity * cos(eccentric_anomaly))
        argument_of_latitude = self.argument_of_perigee + true_anomaly
        s = sin(argument_of_latitude)
        z = radius * s * sin(self.inclination)
        return _OrbitPhase(radius, acos(max(-1.0, min(1.0, z / radius))),
                           s, cos(argument_of_latitude), cos(self.inclination))

    def point(self, mean_anomaly: float, raan: float) -> ErbOrbitSample:
        return self.phase(mean_anomaly).at_node(sin(raan), cos(raan))


@dataclass(frozen=True)
class _OrbitPhase:
    radius: float
    theta: float
    sin_u: float
    cos_u: float
    cos_i: float

    def at_node(self, sin_node: float, cos_node: float) -> ErbOrbitSample:
        # Keep multiplication order: these coordinates identify IRBEM cache entries.
        x = self.radius * (cos_node * self.cos_u - sin_node * self.sin_u * self.cos_i)
        y = self.radius * (sin_node * self.cos_u + cos_node * self.sin_u * self.cos_i)
        return ErbOrbitSample(self.radius, self.theta, atan2(y, x))


def sample_erb_orbit_point(
    *,
    perigee_km: float,
    apogee_km: float,
    inclination_deg: float,
    argument_of_perigee_deg: float = 0.0,
    mean_anomaly_rad: float | None = None,
    raan_rad: float,
    true_anomaly_rad: float | None = None,
) -> ErbOrbitSample:
    """Evaluate a point specified by exactly one of mean and true anomaly."""
    if (mean_anomaly_rad is None) == (true_anomaly_rad is None):
        raise ValueError("Provide exactly one anomaly.")
    for angle in (mean_anomaly_rad if true_anomaly_rad is None else true_anomaly_rad, raan_rad):
        if not isinstance(angle, (float, int)) or isinstance(angle, bool) or not isfinite(angle):
            raise ValueError("ERB mean anomaly and RAAN must be finite angles in radians.")
    geometry = _orbit_geometry(
        perigee_km=perigee_km, apogee_km=apogee_km, inclination_deg=inclination_deg,
        argument_of_perigee_deg=argument_of_perigee_deg,
    )
    if true_anomaly_rad is not None:
        mean_anomaly_rad = geometry.mean_at_true(true_anomaly_rad)
    assert mean_anomaly_rad is not None
    return geometry.point(mean_anomaly_rad % (2.0 * pi), raan_rad % (2.0 * pi))


def sample_erb_orbit_grid(
    *,
    perigee_km: float,
    apogee_km: float,
    inclination_deg: float,
    argument_of_perigee_deg: float = 0.0,
    anomaly_samples: int = 48,
    node_samples: int = 36,
    true_anomaly: bool = False,
) -> ErbOrbitGrid:
    """Sample an orbit over anomaly and RAAN.

    Mean anomaly increases linearly with time in the two-body orbit, so its
    equally spaced nodes have equal time weights. For uniform true anomaly
    use the elapsed-time fractions in phase_weights. RAAN is sampled independently
    as an orientation ensemble; this grid is not a time-propagated trajectory
    over the approximately ten revolutions described in OST Appendix E.1.
    """

    geometry = _orbit_geometry(
        perigee_km=perigee_km,
        apogee_km=apogee_km,
        inclination_deg=inclination_deg,
        argument_of_perigee_deg=argument_of_perigee_deg,
    )

    if anomaly_samples < 1:
        msg = "ERB orbit anomaly sample count must be positive."
        raise ValueError(msg)

    if node_samples < 1:
        msg = "ERB orbit node sample count must be positive."
        raise ValueError(msg)

    samples: list[ErbOrbitSample] = []
    phases = [2.0 * pi * i / anomaly_samples for i in range(anomaly_samples)]
    weights: tuple[float, ...] = ()
    if true_anomaly and geometry.eccentricity and anomaly_samples > 1:
        # A true-anomaly cell occupies delta M / (2 pi) of a period.
        boundaries = [geometry.mean_at_true(v - pi / anomaly_samples) for v in phases]
        weights = tuple(
            ((end - start) % (2 * pi)) / (2 * pi)
            for start, end in zip(boundaries, boundaries[1:] + boundaries[:1], strict=True)
        )
        phases = [geometry.mean_at_true(v) for v in phases]

    states = [geometry.phase(mean_anomaly) for mean_anomaly in phases]
    for node_index in range(node_samples):
        raan = 2.0 * pi * node_index / node_samples
        sn, cn = sin(raan), cos(raan)
        samples.extend(state.at_node(sn, cn) for state in states)

    return ErbOrbitGrid(samples=tuple(samples), phase_weights=weights)


__all__ = [
    "ErbOrbitGrid",
    "ErbOrbitSample",
    "sample_erb_orbit_grid",
    "sample_erb_orbit_point",
]
