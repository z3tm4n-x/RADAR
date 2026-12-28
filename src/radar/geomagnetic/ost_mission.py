"""Time-weighted Appendix Zh access over an exact interval starting at perigee."""
from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from heapq import merge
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


def _disturbed(quiet: Array, coefficients: tuple[float, float, float]) -> Array:
    # For Kp=0..9 the Zh.6 coefficients give A>0 and B<0. Hence delta
    # never increases with Rc and the sorted Rc sequence stays sorted.
    limit, a, b = coefficients
    exponent = a * np.maximum(quiet, MIN_DISTURBANCE_CUTOFF_GV) ** b - 1
    delta = np.minimum(1 + .001 * np.exp(exponent), limit)
    return quiet / delta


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
    values, = _interval_access(
        orbit, ((grid, 1),), duration_s=duration_s, steps_per_orbit=steps_per_orbit,
        raan_deg=raan_deg, kp=kp, mlt_sample_count=mlt_sample_count,
        shadow=shadow, apply_disturbance=apply_disturbance,
    )
    return tuple(values[0].tolist())


MONTHLY_ACCESS_POLICY = "coincident_model_months_v1"


@lru_cache(maxsize=2, typed=True)
def monthly_access(
    orbit: OrbitConfig, grid: RigidityGrid, *, duration_s: float, months: int,
    kp: int, steps_per_orbit: int = MISSION_STEPS_PER_ORBIT,
    mlt_sample_count: int = MISSION_MLT_NODES,
) -> Array:
    """One access per model month. Never restart orbital phase at a boundary."""
    values, = _interval_access(
        orbit, ((grid, months),), duration_s=duration_s, steps_per_orbit=steps_per_orbit,
        kp=kp, mlt_sample_count=mlt_sample_count, raan_deg=0.,
        shadow="geometric", apply_disturbance=True,
    )
    # Cached arrays must not let one project mutate another project's access.
    return np.frombuffer(values.tobytes(), dtype=np.float64).reshape(values.shape)


def joint_access(
    orbit: OrbitConfig, sep: RigidityGrid, gcr: RigidityGrid, *,
    duration_s: float, months: int, kp: int,
) -> tuple[tuple[float, ...], Array]:
    """Same cells and hourly cutoffs, independent grids and time reductions."""
    fixed, monthly = _interval_access(
        orbit, ((sep, 1), (gcr, months)), duration_s=duration_s,
        steps_per_orbit=MISSION_STEPS_PER_ORBIT, kp=kp, mlt_sample_count=MISSION_MLT_NODES,
        raan_deg=0., shadow="geometric", apply_disturbance=True,
    )
    monthly.setflags(write=False)
    return tuple(fixed[0].tolist()), monthly


def _windows(
    grid: RigidityGrid, values: Array, step: float, count: int, duration: float, hours: int,
) -> Iterator[tuple[int, int, Array, Array, Array]]:
    """Yield the original integration blocks, including fractional edge cells."""
    nodes = np.asarray(grid.values_gv, dtype=float)
    width = duration / len(values)
    for i, total in enumerate(values):
        left = i * width
        right = (i + 1) * width if i + 1 < len(values) else duration
        first = math.floor(left / step)
        end = min(count, math.ceil(right / step))
        weight_sum = 0.
        for start in range(first, end, _BLOCK):
            stop = min(start + _BLOCK, end)
            seconds = np.full(stop - start, step)
            if start == first:
                seconds[0] = max(0., min(right, (first + 1) * step) - left)
            if stop == end and (start != first or len(seconds) > 1):
                seconds[-1] = max(0., right - (end - 1) * step)
            weight_sum += float(seconds.sum())
            yield start, stop, seconds, nodes, total
        if not math.isclose(weight_sum, right - left, rel_tol=1e-12):
            raise ArithmeticError("Geomagnetic access cells do not cover the requested interval.")
        total /= (right - left) * hours


def _interval_access(
    orbit: OrbitConfig, requests: tuple[tuple[RigidityGrid, int], ...], *, duration_s: float,
    steps_per_orbit: int, raan_deg: float, kp: int, mlt_sample_count: int,
    shadow: str, apply_disturbance: bool,
) -> tuple[Array, ...]:
    if any(type(n) is not int or n < 1 for _, n in requests):
        raise ValueError("A positive number of access intervals is required.")
    _validate_kp(kp)
    _validate_mlt_sample_count(mlt_sample_count)
    if not math.isfinite(raan_deg) or isinstance(raan_deg, bool) or type(apply_disturbance) is not bool:
        raise ValueError("Invalid node phase or disturbance switch.")
    step, count, _ = mission_grid(orbit, duration_s, steps_per_orbit)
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

    def geometry(start: int, stop: int) -> tuple[Array, Array]:
        indices = np.arange(start, stop)
        times = indices * step
        pos = indices % steps_per_orbit
        u = angles + m.perigee_precession_rad_s * times + anomaly[pos]
        sin_u = np.sin(u)
        lat = np.degrees(np.arcsin(np.clip(sin_u * sin_i, -1, 1)))
        lon = np.degrees(
            np.arctan2(sin_u * cos_i, np.cos(u)) + phase
            + (m.node_precession_rad_s - OST_EARTH_ROTATION_RATE_RAD_S) * times
        )
        return _cutoff(lat, lon, radius[pos]), visible[pos]

    # Windows are consumed in start order, each at most one block long.
    # Two adjacent blocks therefore suffice, even across a month boundary.
    @lru_cache(maxsize=2)
    def cells(block: int) -> Array:
        start = block * _BLOCK
        stop = min(start + _BLOCK, count)
        quiet, sky = geometry(start, stop)
        data = np.empty((2 + len(coefficients), stop - start))
        data[0], data[1] = quiet, sky
        for row, abc in zip(data[2:], coefficients, strict=True):
            row[:] = _disturbed(quiet, abc)
        return data

    outputs = tuple(np.zeros((n, len(grid.values_gv))) for grid, n in requests)
    streams = [
        _windows(grid, out, step, count, duration_s, max(1, len(coefficients)))
        for (grid, _), out in zip(requests, outputs, strict=True)
    ]
    for start, stop, seconds, nodes, total in merge(*streams, key=lambda w: w[0]):
        if len(requests) > 1:
            block, offset = divmod(start, _BLOCK)
            data = cells(block)[:, offset:offset + stop - start]
            missing = stop - start - data.shape[1]
            if missing:
                data = np.concatenate((data, cells(block + 1)[:, :missing]), axis=1)
            quiet, sky = data[0], data[1]
        else:
            quiet, sky = geometry(start, stop)
        order = np.argsort(quiet)
        prefix = np.r_[0., np.cumsum((sky * seconds)[order])]
        if len(requests) > 1:
            thresholds = (row[order] for row in data[2:])
        else:
            sorted_quiet = quiet[order]
            thresholds = (_disturbed(sorted_quiet, abc) for abc in coefficients)
        if not coefficients:
            total += prefix[np.searchsorted(quiet[order], nodes, side="left")]
        for threshold in thresholds:
            total += prefix[np.searchsorted(threshold, nodes, side="left")]
    for values in outputs:
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1 + 1e-11:
            raise ArithmeticError("Invalid mission access.")
        np.minimum(values, 1., out=values)
    return outputs
