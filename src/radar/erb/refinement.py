"""Bounded periodic refinement on the ERB M × RAAN ensemble.

The mean uses a partition of the entire torus. Peak-only probes have no
quadrature weight. Neither convergence nor the sample budget qualifies the
underlying orbit approximation, magnetic convention or Appendix A support.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
from math import isfinite, tau
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from radar.core.project import OrbitConfig
from radar.erb.field import ErbFieldLineSample, ost_l_shell_b_over_b0
from radar.erb.igrf import IgrfCoefficients
from radar.erb.orbit import sample_erb_orbit_point
from radar.erb.ost_tables import OstErbTableSet

_Vector: TypeAlias = NDArray[np.float64]
_Key: TypeAlias = tuple[int, int]
_Cell: TypeAlias = tuple[int, int, int]  # M, RAAN and half-width, in integer lattice units
_Angles: TypeAlias = tuple[float, float]
_Trace: TypeAlias = Callable[[Sequence[_Angles]], Iterable[ErbFieldLineSample]]


@dataclass(frozen=True)
class ErbRefinement:
    """Two uniform doublings for discovery, then a bounded number of local rounds."""

    max_rounds: int = 8
    max_points: int = 80_000
    cells_per_round: int = 320
    workers: int = 1

    def __post_init__(self) -> None:
        for value in (self.max_rounds, self.max_points, self.cells_per_round, self.workers):
            if type(value) is not int or value < 1:
                raise ValueError("ERB refinement limits must be positive integers.")
        if self.max_rounds > 24:
            raise ValueError("ERB refinement depth exceeds the angular resolution budget.")

    def validate_seed(self, anomaly_samples: int, node_samples: int) -> None:
        if any(type(n) is not int or n < 2 for n in (anomaly_samples, node_samples)):
            raise ValueError("Adaptive ERB requires at least two samples per axis.")
        if 16 * anomaly_samples * node_samples > self.max_points:
            raise ValueError("ERB point budget cannot cover the full discovery grid.")


@dataclass(frozen=True)
class RefinedOrbit:
    samples: tuple[ErbFieldLineSample, ...]
    mean_samples: tuple[ErbFieldLineSample, ...]
    mean: tuple[float, ...]
    peak: tuple[float, ...]
    metadata: tuple[tuple[str, str], ...]


def _flux(
    field: ErbFieldLineSample, tables: OstErbTableSet, fraction_max: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if not field.valid:
        zeros = (0.0,) * (len(tables.proton_min.energies_mev) + len(tables.electron_min.energies_mev))
        return zeros, zeros
    # A missing state contributes no term to the full-area quadrature.
    # Never substitute zero *inside* either Lagrange interpolation. Coverage
    # and incomplete reasons are recorded separately by OstErbModel.
    p_min, p_max, e_min, e_max = (
        t.bounded_vector(l_shell=field.l_shell, b_over_b0=field.b_over_b0)
        or (0.0,) * len(t.energies_mev)
        for t in (tables.proton_min, tables.proton_max, tables.electron_min, tables.electron_max)
    )
    mean = tuple(
        (1 - fraction_max) * lo + fraction_max * hi
        for lo, hi in zip(p_min + e_min, p_max + e_max, strict=True)
    )
    return mean, p_min + e_max


def _integrals(values: _Vector, tables: OstErbTableSet) -> _Vector:
    """Same point-sample measure as Spectrum1D.integral_conserved(), per species."""
    split = len(tables.proton_min.energies_mev)
    return np.array([
        np.sum((y[:-1] + y[1:]) * 0.5 * np.diff(energies))
        for y, energies in ((values[:split], tables.proton_min.energies_mev),
                            (values[split:], tables.electron_min.energies_mev))
    ])


def _relative(delta: _Vector, current: _Vector) -> _Vector:
    """A lost positive value fails, a double zero is stable but not a percentage."""
    return np.divide(
        np.abs(delta), current, out=np.where(delta == 0, 0., np.inf), where=current != 0,
    )


def _stencil(cell: _Cell, shape: _Key) -> tuple[_Key, ...]:
    x, y, h = cell
    return tuple(
        ((x + i*h) % shape[0], (y + j*h) % shape[1])
        for j in range(3) for i in range(3)
    )


def _split(cell: _Cell) -> tuple[_Cell, ...]:
    x, y, h = cell
    return tuple((x+i, y+j, h//2) for j in (0, h) for i in (0, h))


def _quadrature(
    leaves: list[_Cell], indices: dict[_Key, int], means: _Vector, shape: _Key,
) -> tuple[_Vector, _Vector, _Vector]:
    """Composite 2×2 trapezoid on each leaf, compared with its four corners."""
    ids = np.asarray([[indices[k] for k in _stencil(c, shape)] for c in leaves])
    area = np.array([(2*h)**2 for _, _, h in leaves], dtype=np.float64) / (shape[0]*shape[1])
    if not np.isclose(area.sum(), 1., rtol=0., atol=1e-13):
        raise ArithmeticError("ERB leaf weights no longer sum to one.")
    corners = sum(means[ids[:, k]] for k in (0, 2, 6, 8))
    edges = sum(means[ids[:, k]] for k in (1, 3, 5, 7))
    high = (corners + 2*edges + 4*means[ids[:, 4]]) / 16
    total = np.sum(high * area[:, None], axis=0)
    residual = np.abs(high - corners / 4) * area[:, None]
    # Rank by the largest contribution to relative error over all channels.
    # A range term also discovers symmetric rises masked by cancellation.
    spread = np.ptp(means[ids], axis=1) * area[:, None]
    scaled = _relative(residual + 0.01 * spread, total)
    return total, _relative(residual.sum(axis=0), total), scaled.max(axis=1)


def _neighbors(key: _Key, step: int, shape: _Key, radius: int = 1) -> set[_Key]:
    x, y = key
    offsets = range(-radius * step, (radius + 1) * step, step)
    return {((x+i) % shape[0], (y+j) % shape[1]) for i in offsets for j in offsets}


def _numbers(values: _Vector) -> list[float | None]:
    return [float(v) if isfinite(v) else None for v in values]


def _peak_seeds(peaks: _Vector, width: int) -> list[tuple[int, int]]:
    """Track competing periodic extrema, not just the largest integral."""
    grid = peaks.reshape(-1, width, peaks.shape[1])
    maxima = grid > 0.
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i or j:
                maxima &= grid >= np.roll(grid, (i, j), axis=(0, 1))
    seeds: list[tuple[int, int]] = []
    for channel, mask in enumerate(maxima.reshape(peaks.shape).T):
        hits = np.flatnonzero(mask)
        order = np.argsort(-peaks[hits, channel], kind="stable")
        seeds.extend((channel, int(index)) for index in hits[order[:4]])
    return seeds


def probe_periodic_peaks(
    grid: _Vector, width: int, rounds: int, evaluate: Callable[[list[_Angles]], _Vector],
) -> None:
    """Search around competing channel maxima without changing the mean grid.

    The callback records all evaluated samples (including missing traces).
    Negative differences and -inf for missing samples cannot seed a search.
    Integer keys make the two seams periodic and avoid double counting probes.
    """
    if type(rounds) is not int or not 1 <= rounds <= 16:
        raise ValueError("Periodic peak search requires 1 to 16 rounds.")
    if grid.ndim != 2 or width < 1 or not len(grid) or len(grid) % width:
        raise ValueError("Expected a complete rectangular peak grid.")
    step = 1 << rounds
    shape = (width * step, (len(grid) // width) * step)
    seeds = {(c, ((i % width) * step, (i // width) * step))
             for c, i in _peak_seeds(grid, width)}
    extra: dict[_Key, _Vector] = {}

    def base(k: _Key) -> bool:
        return k[0] % step == 0 and k[1] % step == 0

    def values(k: _Key) -> _Vector:
        if base(k):
            row: _Vector = grid[k[1] // step * width + k[0] // step]
            return row
        return extra[k]

    # Track nearby and wider ridges independently. Share the expensive field
    # evaluations, not the choice of direction at a fork on a quantized map.
    def search(radius: int) -> Iterator[set[_Key]]:
        tracks = seeds
        seen: set[_Key] = set()
        for level in range(1, rounds + 1):
            half = step >> level
            patches = {k: _neighbors(k, half, shape, radius if level <= 3 else 2)
                       for k in {p for _, p in tracks}}
            probes = {q for patch in patches.values() for q in patch if not base(q)} - seen
            yield probes
            if not probes:
                continue
            seen.update(probes)
            fresh = sorted(probes)
            rows = np.array([extra[q] for q in fresh])
            tracks = advance(tracks, patches, fresh, rows)

    def advance(tracks: set[tuple[int, _Key]], patches: dict[_Key, set[_Key]],
                fresh: list[_Key], rows: _Vector) -> set[tuple[int, _Key]]:
        # On a quantized plateau keep the centre, not the smallest longitude.
        tracks = {(c, max(sorted(patches[k]), key=lambda q: (values(q)[c], q == k)))
                  for c, k in tracks}
        # A probe for one channel can discover a stronger peak in another.
        for c, i in enumerate(rows.argmax(axis=0)):
            if rows[i, c] > 0 and rows[i, c] > max(
                (values(k)[c] for channel, k in tracks if channel == c), default=0.,
            ):
                tracks.add((c, fresh[i]))
        return tracks

    for nearby, wide in zip(search(2), search(8), strict=True):
        fresh = sorted((nearby | wide) - extra.keys())
        if not fresh:
            continue
        rows = evaluate([(tau * i / shape[0], tau * j / shape[1]) for i, j in fresh])
        if rows.shape != (len(fresh), grid.shape[1]) or np.isnan(rows).any() or np.isposinf(rows).any():
            raise ValueError("Invalid ERB peak probe batch.")
        extra.update(zip(fresh, rows, strict=True))


def _refine(
    *, trace: _Trace, tables: OstErbTableSet, fraction_max: float,
    anomaly_samples: int, node_samples: int, policy: ErbRefinement,
) -> RefinedOrbit:
    policy.validate_seed(anomaly_samples, node_samples)
    if not 0 <= fraction_max <= 1:
        raise ValueError("Invalid ERB solar weighting.")
    step = 2 ** policy.max_rounds
    width = 4 * anomaly_samples
    shape = (width * step, 4 * node_samples * step)
    keys: list[_Key] = []
    indices: dict[_Key, int] = {}
    fields: list[ErbFieldLineSample] = []
    n = len(tables.proton_min.energies_mev) + len(tables.electron_min.energies_mev)
    means = np.empty((0, n))
    peaks = np.empty((0, n))

    def angles(k: _Key) -> _Angles:
        return (tau * k[0] / shape[0], tau * k[1] / shape[1])

    def extend(fresh: list[_Key]) -> None:
        nonlocal means, peaks
        rows = list(trace([angles(k) for k in fresh]))
        if len(rows) != len(fresh):
            raise ValueError("Incomplete ERB trace batch.")
        values = np.asarray([_flux(f, tables, fraction_max) for f in rows])
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise ValueError("Invalid ERB refinement flux.")
        indices.update((k, len(keys)+i) for i, k in enumerate(fresh))
        keys.extend(fresh)
        fields.extend(rows)
        means = np.vstack((means, values[:, 0]))
        peaks = np.vstack((peaks, values[:, 1]))

    extend([(i, j) for j in range(0, shape[1], step) for i in range(0, shape[0], step)])
    leaves = [(i, j, step) for j in range(0, shape[1], 2*step)
              for i in range(0, shape[0], 2*step)]
    seeds = _peak_seeds(peaks, width)
    mean, errors, priority = _quadrature(leaves, indices, means, shape)
    peak = peaks.max(axis=0)
    history: list[dict[str, object]] = []
    stop = "round_limit"
    streak = 0
    for level in range(1, policy.max_rounds + 1):
        half = step >> level
        # Also pursue any new leader discovered by the quadrature.
        winners = [(i, int(index)) for i, index in enumerate(peaks.argmax(axis=0)) if peak[i] > 0]
        tracks = sorted(set(seeds + winners))
        patches = [_neighbors(keys[index], half, shape) for _, index in tracks]
        fresh: set[_Key] = set().union(*patches)
        fresh.difference_update(indices)
        if len(fresh) + len(keys) > policy.max_points:
            stop = "point_limit"
            break
        selected: set[int] = set()
        limited = False
        for idx in np.argsort(-priority, kind="stable")[:policy.cells_per_round]:
            if priority[idx] == 0:
                break
            children = _split(leaves[idx])
            needed = {k for c in children for k in _stencil(c, shape) if k not in indices}
            if len(keys) + len(fresh) + len(needed - fresh) > policy.max_points:
                limited = True
                break
            fresh.update(needed)
            selected.add(int(idx))
        if not fresh and not selected:
            stop = "point_limit" if limited else "no_new_samples"
            break
        if fresh:
            extend(sorted(fresh))
        seeds = [
            (channel, max((indices[k] for k in sorted(patch)), key=lambda r: peaks[r, channel]))
            for (channel, _), patch in zip(tracks, patches, strict=True)
        ]
        leaves = [child for idx, cell in enumerate(leaves)
                  for child in (_split(cell) if idx in selected else (cell,))]
        new_mean, errors, priority = _quadrature(leaves, indices, means, shape)
        new_peak = peaks.max(axis=0)
        changes: dict[str, object] = {}
        # A peak-only probe can reveal positive mean support in a cell whose
        # quadrature nodes are all zero. It has no time weight, but it is a
        # witness against declaring the zero integral stable.
        unrepresented = np.flatnonzero((new_mean == 0) & (means.max(axis=0) > 0))
        stable = bool(fresh and not unrepresented.size and np.all(errors < 0.0025)
                      and all(f.valid for f in fields))
        for name, old, new in (("mean", mean, new_mean), ("peak", peak, new_peak)):
            previous, current = _integrals(old, tables), _integrals(new, tables)
            point_change = _relative(old-new, new)
            integral_change = _relative(previous-current, current)
            changes[name] = {
                "values": new.tolist(), "integrals": current.tolist(),
                "relative_change": _numbers(point_change),
                "integral_change": _numbers(integral_change),
            }
            stable &= bool(np.all(point_change < 0.01) and np.all(integral_change < 0.01))
        mean, peak = new_mean, new_peak
        history.append({"round": level, "unique": len(keys), "split": len(selected),
                        "unrepresented_mean_channels": unrepresented.tolist(),
                        "estimated_mean_error": _numbers(errors), **changes})
        streak = streak + 1 if stable else 0
        if limited:
            stop = "point_limit"
            break
        if streak >= 2:
            stop = "two_stable_rounds"
            break

    locations: list[list[float] | None] = []
    for channel, index in enumerate(peaks.argmax(axis=0)):
        if peak[channel] == 0:
            locations.append(None)
            continue
        m, omega = angles(keys[index])
        f = fields[index]
        locations.append([m, omega, f.l_shell, f.b_over_b0])
    # Peak-only probes have no area. Only final leaf stencils have nonzero
    # weights in the composite trapezoid used for the reported mean.
    weighted = {indices[k] for cell in leaves for k in _stencil(cell, shape)}
    mean_samples = tuple(f for i, f in enumerate(fields) if i in weighted)
    metadata = (
        ("adaptive_mean_rule", "periodic_area_weighted_nested_trapezoid_v1"),
        ("adaptive_mean_points", str(len(mean_samples))),
        ("adaptive_peak_rule", "periodic_independent_local_maxima_v1"),
        ("adaptive_unique_points", str(len(keys))),
        ("adaptive_leaf_count", str(len(leaves))),
        ("adaptive_stop", stop),
        ("adaptive_limits", f"{policy.max_points}/{policy.max_rounds}/{policy.cells_per_round}"),
        ("adaptive_thresholds", "node,integral<0.01;mean_residual<0.0025;two_rounds"),
        ("adaptive_channel_order", "protons_then_electrons_in_table_energy_order"),
        ("adaptive_peak_M_Omega_rad_L_B_over_B0", json.dumps(locations, allow_nan=False)),
        ("adaptive_rounds", json.dumps(history, allow_nan=False, separators=(",", ":"))),
    )
    return RefinedOrbit(
        tuple(fields), mean_samples, tuple(map(float, mean)), tuple(map(float, peak)), metadata,
    )


def _trace_point(
    angles: _Angles, *, orbit: OrbitConfig, coefficients: IgrfCoefficients,
) -> ErbFieldLineSample:
    sample = sample_erb_orbit_point(
        perigee_km=orbit.perigee_altitude_km, apogee_km=orbit.apogee_altitude_km,
        inclination_deg=orbit.inclination_deg, argument_of_perigee_deg=orbit.argument_of_perigee_deg,
        mean_anomaly_rad=angles[0], raan_rad=angles[1],
    )
    return ost_l_shell_b_over_b0(sample, coefficients)


def refine_erb_orbit(
    *, orbit: OrbitConfig, coefficients: IgrfCoefficients, tables: OstErbTableSet,
    fraction_max: float, anomaly_samples: int, node_samples: int, policy: ErbRefinement,
) -> RefinedOrbit:
    """Evaluate the same OST magnetic field and tables at every new angular pair."""
    point = partial(_trace_point, orbit=orbit, coefficients=coefficients)

    def run(trace: _Trace) -> RefinedOrbit:
        return _refine(trace=trace, tables=tables, fraction_max=fraction_max,
                       anomaly_samples=anomaly_samples, node_samples=node_samples, policy=policy)

    if policy.workers == 1:
        return run(lambda points: map(point, points))
    with ProcessPoolExecutor(max_workers=policy.workers) as pool:
        return run(lambda points: pool.map(point, points, chunksize=32))
