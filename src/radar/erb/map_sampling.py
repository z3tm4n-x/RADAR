"""Orbit-space sampling only. Do not interpolate flux or change TRARA branches."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from math import pi, tau

import numpy as np
from numpy.typing import NDArray

from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM
from radar.erb.irbem import AE8_LIMITS, AP8_LIMITS, Track
from radar.erb.orbit import ErbOrbitSample
from radar.erb.radbelt import RadbeltAscMap

Vector = NDArray[np.float64]
Fields = tuple[Track, Track]
Trace = Callable[[tuple[ErbOrbitSample, ...]], Fields]


def _address(fields: Fields, maps: dict[str, RadbeltAscMap]) -> Vector:
    """Same domain tests, L and B/B0 integer addresses as the map operator."""
    parts = []
    for name in ("AP8MIN", "AP8MAX", "AE8MIN", "AE8MAX"):
        track = fields[int(name == "AP8MAX")]
        ok = track.in_range(AP8_LIMITS if name.startswith("AP") else AE8_LIMITS)
        il, ib = maps[name].descriptor[4:6]
        parts.append(np.where(ok, np.floor(track.shell * il), -1.0))
        parts.append(np.where(ok, np.floor((np.maximum(1.0, track.ratio) - 1) * ib), -1.0))
    return np.column_stack(parts)


def longitude_ring(
    altitude: float, sectors: int, maps: dict[str, RadbeltAscMap], trace: Trace
) -> tuple[Fields, Vector]:
    """Circular equatorial time is uniform in geographic longitude, in either direction.

    Use a dyadic mesh shared across all four maps. A sampled address change (including
    an unavailable trace) bisects the arc. Identical endpoints are a stopping heuristic,
    not proof of constant flux: compare against a second, finer starting mesh.
    """
    if sectors < 1:
        raise ValueError("Expected a positive ring resolution")
    radius = EARTH_REFERENCE_RADIUS_KM + altitude
    size = sectors * 256
    ticks = np.arange(0, size, 64)
    batches: list[Fields] = []
    indices = []
    addresses = []
    while True:
        points = tuple(ErbOrbitSample(radius, pi / 2, tau * int(j) / size) for j in ticks)
        fields = trace(points)
        for t in fields:
            if len(t.shell) != len(points) or t.irbem_sha256 != fields[0].irbem_sha256:
                raise ValueError("Inconsistent IRBEM ring traces")
        if batches and fields[0].irbem_sha256 != batches[0][0].irbem_sha256:
            raise ValueError("IRBEM binary changed during ring refinement")
        batches.append(fields)
        indices.append(ticks)
        addresses.append(_address(fields, maps))
        raw = np.concatenate(indices)
        order = np.argsort(raw)
        x = raw[order]
        spans = np.diff(np.r_[x, size])
        addr = np.vstack(addresses)[order]
        change = np.any(addr != np.roll(addr, -1, axis=0), axis=1)
        split = change & (spans > 1)
        if not split.any():
            break
        ticks = x[split] + spans[split] // 2

    def merge(i: int) -> Track:
        return replace(
            batches[0][i],
            shell=np.concatenate([b[i].shell for b in batches])[order],
            ratio=np.concatenate([b[i].ratio for b in batches])[order],
            negative_lm_count=sum(b[i].negative_lm_count for b in batches),
        )

    # Periodic trapezoid, including the last-to-first interval. Never renormalize
    # to the subset of valid or nonzero samples.
    return (merge(0), merge(1)), (spans + np.roll(spans, 1)) / (2 * size)


def shared_contours(table: RadbeltAscMap) -> list[tuple[float, float, float]]:
    """Adjacent L rows with a coincident contour can have a one-address jump.

    ASC rows contain initial log flux followed by cumulative B increments.
    Only use the coincidence to locate probes, never to assign a flux.
    """
    data = table.map_values
    il, ib = table.descriptor[4:6]
    cells: set[tuple[float, float, float]] = set()
    for start, (_, offsets) in table._row_index.items():
        for left, right in zip(offsets, offsets[1:]):
            a, b = start - 1 + left, start - 1 + right
            if data[a] < 4 or data[b] < 4 or data[a + 2] != data[b + 2]:
                continue
            if data[a + 1] >= data[b + 1]:
                continue
            level = 0
            for j in range(3, min(data[a], data[b])):
                if data[a + j] != data[b + j]:
                    break
                level += data[a + j]
                cells.add((data[a + 1] / il, data[b + 1] / il, 1 + (level + 0.5) / ib))
    return sorted(cells)


def probe_contours(
    track: Track,
    width: int,
    table: RadbeltAscMap,
    evaluate: Callable[[list[tuple[float, float]]], Track],
) -> int:
    """Locate thin B-address strips on periodic grid edges, then retrace actual points."""
    contours = shared_contours(table)
    if not contours:
        return 0
    height = len(track.shell) // width
    limits = AP8_LIMITS if table.name.startswith("AP") else AE8_LIMITS
    valid = track.in_range(limits)
    total = 0
    cells = np.arange(len(valid)).reshape(height, width)
    for axis in (0, 1):
        next_idx = np.roll(cells, -1, axis=axis).ravel()
        left = np.flatnonzero(valid & valid[next_idx])
        right = next_idx[left]
        ba, bb = track.ratio[left], track.ratio[right]
        la, lb = track.shell[left], track.shell[right]
        for low, high, target in contours:
            where = np.flatnonzero(
                (np.minimum(ba, bb) <= target)
                & (np.maximum(ba, bb) >= target)
                & (ba != bb)
                & (np.maximum(la, lb) >= low)
                & (np.minimum(la, lb) < high)
            )
            if not len(where):
                continue
            pos = left[where]
            start = ba[where]
            stop = bb[where]

            # A narrow strip can extend almost to the NEXT L row between
            # adjacent grid lines. Bracket on parallel lines inside each
            # neighbouring cell as well. Never interpolate shell or flux.
            shifts = np.arange(-4, 5, dtype=float) / 8
            offset = np.tile(shifts[shifts != 0], len(pos))
            base = np.repeat(pos, len(shifts) - 1)
            phase = base % width + (offset if axis == 0 else 0)
            node = base // width + (offset if axis == 1 else 0)
            endpoints = _angles(
                np.r_[phase, phase + int(axis == 1)],
                np.r_[node, node + int(axis == 0)],
                width,
                height,
            )
            extra = evaluate(endpoints)
            total += len(endpoints)
            good_a, good_b = np.split(extra.in_range(limits), 2)
            a, b = np.split(extra.ratio, 2)
            use = (
                good_a
                & good_b
                & (a != b)
                & (np.minimum(a, b) <= target)
                & (np.maximum(a, b) >= target)
            )
            phase = np.r_[pos % width, phase[use]]
            node = np.r_[pos // width, node[use]]
            start = np.r_[start, a[use]]
            stop = np.r_[stop, b[use]]
            lo = np.zeros(len(start))
            hi = np.ones(len(start))
            # Bisection fallback for highly curved edges. Probe times have zero weight.
            for iteration in range(12):
                fraction = (target - start) / (stop - start)
                if iteration >= 2:
                    fraction.fill(0.5)
                s = lo + (hi - lo) * fraction
                angles = _angles(
                    phase + (s if axis == 1 else 0), node + (s if axis == 0 else 0), width, height
                )
                probe = evaluate(angles)
                total += len(angles)
                b = probe.ratio
                scale = table.descriptor[5]
                keep = probe.in_range(limits) & (
                    np.floor((b - 1) * scale) != round((target - 1) * scale - 0.5)
                )
                if not keep.any():
                    break
                same = (b < target) == (start < target)
                lo, hi = np.where(same, s, lo)[keep], np.where(same, hi, s)[keep]
                start, stop = np.where(same, b, start)[keep], np.where(same, stop, b)[keep]
                phase, node = phase[keep], node[keep]
    return total


def _angles(phase: Vector, node: Vector, width: int, height: int) -> list[tuple[float, float]]:
    return list(
        zip((tau * (phase % width) / width).tolist(), (tau * (node % height) / height).tolist())
    )
