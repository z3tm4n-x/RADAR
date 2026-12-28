"""Time-weighted Appendix Zh access over an exact interval starting at perigee."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from numpy.typing import NDArray

from radar.core.constants import DEFAULT_KP
from radar.core.project import OrbitConfig
from radar.geomagnetic.ost import (
    EARTH_RADIUS_KM,
    OST_CUTOFF_REFERENCE_ALTITUDE_KM,
    OST_VERTICAL_CUTOFF_RIGIDITY_GV,
)
from radar.geomagnetic.ost_disturbance import (
    MIN_DISTURBANCE_CUTOFF_GV,
    _validate_kp,
    _validate_mlt_sample_count,
    ost_disturbance_coefficients,
)
from radar.geomagnetic.ost_orbit import (
    OST_EARTH_ROTATION_RATE_RAD_S,
    _orbit_motion,
    _solve_kepler_elliptic,
    _time_block_bounds,
    _true_anomaly_from_eccentric_anomaly,
)
from radar.geomagnetic.rigidity import RigidityGrid

Array = NDArray[np.float64]
MISSION_STEPS_PER_ORBIT = 120
MISSION_MLT_NODES = 24
# v4: the energy grid and interpolation now both use Zh.2 with 938 MeV.
MISSION_ACCESS_VERSION = "appendix_zh_mission_access_v4"
_BLOCK = 65536
_TABLE = np.asarray(OST_VERTICAL_CUTOFF_RIGIDITY_GV)


def mission_grid(orbit: OrbitConfig, duration_s: float, steps_per_orbit: int) -> tuple[float, int, float]:
    """Return step, number of left cells and the actual duration of the last cell."""
    if type(steps_per_orbit) is not int or steps_per_orbit < 4:
        raise ValueError("Invalid orbital sample density.")
    if isinstance(duration_s, bool) or not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Expected a finite positive access interval.")
    step = _orbit_motion(orbit).orbital_period_s / steps_per_orbit
    count = math.ceil(duration_s / step)
    if count > 1 and (count - 1) * step >= duration_s:
        count -= 1
    if count * step < duration_s:
        count += 1
    _time_block_bounds(0, count, step)
    last = duration_s - (count - 1) * step
    if not 0 < last <= step + 2 * math.ulp(duration_s):
        raise ValueError("Invalid last access cell.")
    return step, count, last


def _cutoff(latitude: Array, longitude: Array, radius: Array) -> Array:
    """Table Zh.1: same bilinear stencil, seam and latitude clamp as ost.py."""
    y = (85.0 - np.clip(latitude, -85., 85.)) / 5
    x = longitude % 360. / 30
    i = np.minimum(y.astype(np.intp), len(_TABLE) - 2)
    j = x.astype(np.intp) % _TABLE.shape[1]
    k = (j + 1) % _TABLE.shape[1]
    dx = x - np.floor(x)
    a = _TABLE[i, j] + (_TABLE[i, k] - _TABLE[i, j]) * dx
    b = _TABLE[i + 1, j] + (_TABLE[i + 1, k] - _TABLE[i + 1, j]) * dx
    return np.asarray((a + (b - a) * (y - i)) * (
        (EARTH_RADIUS_KM + OST_CUTOFF_REFERENCE_ALTITUDE_KM) / radius
    ) ** 2)


def _shadow(radius: Array, policy: str) -> Array:
    eta = EARTH_RADIUS_KM / radius
    if policy == "geometric":
        return np.asarray((1 + np.sqrt(np.maximum(0., 1 - eta * eta))) / 2)
    if policy == "printed":
        # cos(atan(eta/(1-eta)^2)), including its limiting value at eta=1.
        d = (1 - eta) ** 2
        return np.asarray((1 + d / np.hypot(d, eta)) / 2)
    if policy == "none":
        return np.ones_like(radius)
    raise ValueError("Unknown Earth shadow policy.")


def _pass_indices(quiet: Array, grid: Array, coefficients: tuple[float, float, float]) -> NDArray[np.intp]:
    # For Kp=0..9 the Zh.6 coefficients give A>0 and B<0. Hence delta
    # never increases with Rc and the sorted Rc sequence stays sorted.
    limit, a, b = coefficients
    exponent = a * np.maximum(quiet, MIN_DISTURBANCE_CUTOFF_GV) ** b - 1
    delta = np.minimum(1 + .001 * np.exp(exponent), limit)
    return np.searchsorted(quiet / delta, grid, side="left")


@lru_cache(maxsize=24, typed=True)
def mission_access(
    orbit: OrbitConfig, grid: RigidityGrid, *, duration_s: float, steps_per_orbit: int,
    raan_deg: float = 0., kp: int = DEFAULT_KP, mlt_sample_count: int = MISSION_MLT_NODES,
    shadow: str = "geometric", apply_disturbance: bool = True,
) -> tuple[float, ...]:
    """Mean of shadow times strict access, never a fluence or a maximum.

    Only the periodic Kepler solution repeats. Secular motion and rotation
    use global time, including on the last partial revolution. Each block
    needs one sorted quiet-cutoff sequence and a prefix of visible seconds,
    not a trajectory × local-time × energy array.
    """
    _validate_kp(kp)
    _validate_mlt_sample_count(mlt_sample_count)
    if not math.isfinite(raan_deg) or isinstance(raan_deg, bool) or type(apply_disturbance) is not bool:
        raise ValueError("Invalid node phase or disturbance switch.")
    step, count, last = mission_grid(orbit, duration_s, steps_per_orbit)
    m = _orbit_motion(orbit)
    e = m.eccentricity
    eccentric = [_solve_kepler_elliptic(m.mean_motion_rad_s * (i * step), e)
                 for i in range(min(count, steps_per_orbit))]
    radius = m.semi_major_axis_km * (1 - e * np.cos(eccentric))
    anomaly = np.array([_true_anomaly_from_eccentric_anomaly(x, e) for x in eccentric])
    visible = _shadow(radius, shadow)
    sin_i = math.sin(m.inclination_rad)
    cos_i = math.cos(m.inclination_rad)
    angles = math.radians(orbit.argument_of_perigee_deg)
    phase = math.radians(raan_deg)
    coefficients = [
        ost_disturbance_coefficients(kp=kp, magnetic_local_time_hours=24 * i / mlt_sample_count)
        for i in range(mlt_sample_count)
    ] if apply_disturbance else []
    nodes = np.asarray(grid.values_gv, dtype=float)
    total = np.zeros_like(nodes)
    weight_sum = 0.
    for start in range(0, count, _BLOCK):
        stop = min(start + _BLOCK, count)
        indices = np.arange(start, stop)
        times = indices * step
        pos = indices % steps_per_orbit
        u = angles + m.perigee_precession_rad_s * times + anomaly[pos]
        lat = np.degrees(np.arcsin(np.clip(np.sin(u) * sin_i, -1, 1)))
        lon = np.degrees(
            np.arctan2(np.sin(u) * cos_i, np.cos(u)) + phase
            + (m.node_precession_rad_s - OST_EARTH_ROTATION_RATE_RAD_S) * times
        )
        cutoffs = _cutoff(lat, lon, radius[pos])
        weights = visible[pos] * step
        weight_sum += (len(pos) - int(stop == count)) * step
        if stop == count:
            weights[-1] = visible[pos[-1]] * last
            weight_sum += last
        order = np.argsort(cutoffs)
        quiet = cutoffs[order]
        prefix = np.r_[0., np.cumsum(weights[order])]
        if coefficients:
            for abc in coefficients:
                total += prefix[_pass_indices(quiet, nodes, abc)]
        else:
            total += prefix[np.searchsorted(quiet, nodes, side="left")]
    if not math.isclose(weight_sum, duration_s, rel_tol=1e-12):
        raise ArithmeticError("Geomagnetic access cells do not cover the requested interval.")
    result = total / (duration_s * max(1, len(coefficients)))
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1 + 1e-11:
        raise ArithmeticError("Invalid mission access.")
    return tuple(np.minimum(result, 1.).tolist())
