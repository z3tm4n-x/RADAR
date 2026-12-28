"""IRENE Mean estimate on representative turns, separate from the all-turn mode."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, floor

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

from radar.core.project import OrbitConfig
from radar.erb.irene import _MissionIntegral, _PeakBrackets, _period, _positions_at_seconds
from radar.erb.irene_cache import Block
from radar.erb.irene_mission import Array, cell_widths, turn_design
from radar.erb.workers import ordered_pairs
from radar.geomagnetic.ost_orbit import OST_EARTH_ROTATION_RATE_RAD_S, _orbit_motion


def select(
    orbit: OrbitConfig, ids: NDArray[np.int64], count: int, balanced: bool
) -> NDArray[np.intp]:
    """Choose one turn per time stratum. Never consult flux or dense winners."""
    if not 0 < count <= len(ids):
        raise ValueError("Invalid sample size.")
    if not balanced:
        return np.argsort(ids[:count])
    # Circular inclined: longitude of the ascending node nearest each
    # nominal turn start. Elliptical: longitude at perigee (argument drifts).
    motion = _orbit_motion(orbit)
    times = ids * motion.orbital_period_s
    if motion.eccentricity == 0 and orbit.inclination_deg != 0:
        u = np.deg2rad(orbit.argument_of_perigee_deg) + times * motion.perigee_precession_rad_s
        times = times - ((u + np.pi) % (2 * np.pi) - np.pi) / (
            motion.mean_motion_rad_s + motion.perigee_precession_rad_s
        )
        longitude = times * (motion.node_precession_rad_s - OST_EARTH_ROTATION_RATE_RAD_S)
    else:
        pos = _positions_at_seconds(orbit, 0, np.sort(times))
        longitude = np.arctan2(pos[:, 2], pos[:, 1])[np.argsort(np.argsort(times))]
    order = np.argsort(ids)
    # Unequal strata differ by one turn. Pad each short group with its own
    # last candidate to make a rectangular assignment, never an adjacent turn.
    starts = np.arange(count + 1) * len(ids) // count
    columns = np.arange(np.diff(starts).max())
    groups = order[np.minimum(starts[:-1, None] + columns, starts[1:, None] - 1)]
    # Minimum quadratic angular discrepancy to equally spaced longitude targets.
    targets = (np.arange(count) + 0.5) / count
    # Minimise one stratum at a time: memory does not grow as N * count.
    costs = np.empty((count, count))
    best = np.empty_like(costs, dtype=np.intp)
    for i, group in enumerate(groups):
        delta = (longitude[group, None] / (2 * np.pi) - targets + 0.5) % 1 - 0.5
        square = delta**2
        costs[i] = square.min(axis=0)
        best[i] = group[square.argmin(axis=0)]
    row, col = linear_sum_assignment(costs)
    return np.asarray(best[row, col], dtype=np.intp)


@dataclass(frozen=True)
class TurnSample:
    ids: NDArray[np.int64]
    times: Array
    weights: Array
    method: str
    membership: NDArray[np.int8] | None = None


def representative_turns(orbit: OrbitConfig, seconds: float, *, group: int = 1) -> TurnSample:
    period = _period(orbit)
    complete = floor(seconds / period)
    count = 512 if orbit.apogee_altitude_km < 2000 else 128
    groups = None
    if complete <= count:
        ids = np.arange(complete, dtype=np.int64)
        method = "all_available"
    elif orbit.inclination_deg == 0 and orbit.perigee_altitude_km == orbit.apogee_altitude_km:
        # Sampling fewer than two candidates per stratum can duplicate a Sobol index.
        if complete < count * 2:
            ids = np.arange(complete, dtype=np.int64)
            method = "all_available"
        else:
            ids = np.sort(turn_design(complete, count)[0])
            method = "sobol_time_20261220"
    else:
        pool = np.arange(complete, dtype=np.int64)
        ids = pool[select(orbit, pool, count, True)]
        method = "stratified_time_longitude"
        if count == 512 and complete >= 2 * count:
            temporal = turn_design(complete, count)[0]
            union = np.union1d(ids, temporal)
            groups = np.isin(union, ids).astype(np.int8) + 2 * np.isin(union, temporal).astype(
                np.int8
            )
            ids = union
            method = "paired_time_longitude_sobol_20261220"
    if type(group) is not int or group not in (1, 2, 4):
        raise ValueError("Invalid fast IRENE time grouping.")
    widths = cell_widths(orbit)
    if group != 1:
        # Regroup within a turn only. Include a short final group and
        # recalculate its midpoint, never reuse the first parent's flux.
        widths = np.add.reduceat(widths, np.arange(0, len(widths), group))
    step = period / int(widths.sum())
    dt = widths * step
    mid = ids[:, None] * period + (np.cumsum(dt) - dt / 2)
    tail = (complete * widths.sum() + np.cumsum(widths) - widths) * step
    tail = tail[tail < seconds]
    last = np.minimum(dt[: len(tail)], seconds - tail)
    weight = complete / len(ids) if len(ids) else 1.0
    times = np.r_[mid.ravel(), tail + last / 2]
    membership = None
    if groups is None:
        weights = np.r_[np.tile(dt * weight, len(ids)), last]
    else:
        # Two equal estimates, not equal weighting of the union. Both include
        # the same partial turn; half of each tail gives exactly one tail.
        factors = np.where(groups == 3, 1.0, 0.5) * complete / count
        weights = np.r_[(factors[:, None] * dt).ravel(), last]
        membership = np.r_[np.repeat(groups, len(dt)), np.full(len(last), 3, dtype=np.int8)]
    if (
        len(times) == 0
        or np.any(np.diff(times) <= 0)
        or np.any(weights <= 0)
        or times[0] <= 0
        or times[-1] >= seconds
        or not np.isclose(weights.sum(), seconds, rtol=1e-12, atol=1e-6)
    ):
        raise ValueError("Invalid IRENE representative turns or duration weights.")
    return TurnSample(ids, times, weights, method, membership)


def paired_midpoints(
    sample: TurnSample,
    orbit: OrbitConfig,
    epoch: float,
    block_rows: int,
    reduce: Callable[[Array, Array | None], tuple[Block, Block]],
    accumulators: tuple[_MissionIntegral, _MissionIntegral],
    limit: int | None,
    durations: list[float],
) -> list[_PeakBrackets]:
    """Run each unique midpoint once; keep one winner per design and channel."""
    groups = sample.membership
    if groups is None:
        raise ValueError("Missing IRENE turn membership.")
    chunks = []
    for group in (1, 2, 3):
        indices = np.flatnonzero(groups == group)
        if len(indices):
            chunks.extend(np.array_split(indices, ceil(len(indices) / block_rows)))

    def run(idx: NDArray[np.intp]) -> tuple[NDArray[np.intp], tuple[Block, Block]]:
        pos = _positions_at_seconds(orbit, epoch, sample.times[idx])
        return idx, reduce(pos, sample.weights[idx])

    peaks = [[np.zeros_like(a.peak) for a in accumulators] for _ in range(2)]
    winners = [[np.zeros(len(a.peak), dtype=np.intp) for a in accumulators] for _ in range(2)]
    for idx, parts in ordered_pairs(run, iter(chunks), limit):
        durations.append(float(sample.weights[idx].sum()))
        for i, part in enumerate(parts):
            part.add_values(accumulators[i])
            rows = idx[part.argmax]
            for j in range(2):
                if groups[idx[0]] & (1 << j):
                    best, where = peaks[j][i], winners[j][i]
                    change = (part.peak > best) | ((part.peak == best) & (rows < where))
                    where[change] = rows[change]
                    np.maximum(best, part.peak, out=best)
    brackets = []
    for j in range(2):
        for i, acc in enumerate(accumulators):
            tracking = _PeakBrackets(len(acc.grid))
            active = np.flatnonzero(peaks[j][i] > 0)
            tracking.update(sample.times, active, winners[j][i][active])
            brackets.append(tracking)
    return brackets


def clip_brackets(brackets: _PeakBrackets, period: float, seconds: float) -> None:
    """The neighbour in a different turn can be months away. Never refine over that gap."""
    a = brackets.triples
    mask = np.isfinite(a[:, 1])
    start = np.floor(a[mask, 1] / period) * period
    a[mask, 0] = np.maximum(start, a[mask, 0])
    a[mask, 2] = np.minimum(start + period, np.where(np.isnan(a[mask, 2]), seconds, a[mask, 2]))


def combine_probes(parts: list[Block]) -> Block:
    """Reduce zero-weight probes in chronological order, also for cached blocks."""
    if not parts or any(b.fluence is not None for b in parts):
        raise ValueError("Expected peak probes only.")
    peaks = np.asarray([b.peak for b in parts])
    offsets = np.cumsum([0] + [b.size for b in parts])
    index = np.asarray([b.argmax for b in parts]) + offsets[:-1, None]
    return Block(
        size=int(offsets[-1]),
        peak=peaks.max(axis=0).tolist(),
        argmax=index[peaks.argmax(axis=0), np.arange(peaks.shape[1])].tolist(),
        fluence=None,
        counts={k: sum(b.counts[k] for b in parts) for k in parts[0].counts},
        flux_sha256=sha256(b"".join(bytes.fromhex(b.flux_sha256) for b in parts)).hexdigest(),
        adiabat_sha256=sha256(b"".join(bytes.fromhex(b.adiabat_sha256) for b in parts)).hexdigest(),
    )
