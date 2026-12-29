"""Conservative pushforward of a represented energy density through L(E).

Point samples are piecewise linear; explicit bin averages are piecewise
constant on explicit edges. Neither interpolation extends the source or
stopping table. No stopping convention or physical cutoff is imposed here.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from math import frexp, fsum, isclose, isfinite, ldexp, ulp
from numbers import Real
from sys import float_info


def _validate(values: tuple[float, ...], name: str, *, ordered: bool = False) -> None:
    try:
        invalid = any(
            isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v < 0
            for v in values
        )
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite nonnegative numbers.") from exc
    if invalid:
        raise ValueError(f"{name} must be finite nonnegative numbers, not booleans.")
    if ordered and (len(values) < 2 or any(a >= b for a, b in zip(values, values[1:]))):
        raise ValueError(f"{name} needs at least two strictly increasing coordinates.")


def _validate_axes(
    energy: tuple[float, ...], table_energy: tuple[float, ...], table_let: tuple[float, ...],
) -> None:
    _validate(energy, "Source energy", ordered=True)
    _validate(table_energy, "Si energy", ordered=True)
    _validate(table_let, "Si LET")
    if len(table_energy) != len(table_let):
        raise ValueError("Si energy and LET lengths must match.")


def _lerp(a: float, b: float, ya: float, yb: float, x: float) -> float:
    # Anchor at the smaller ordinate, with its weight calculated from a
    # coordinate difference rather than 1-f; avoids cancellative subtraction
    # of nearly equal large values on the descending side of a peak.
    if x == a or ya == yb:
        return ya
    if x == b:
        return yb
    span = x - a if ya < yb else b - x
    ratio = span / (b - a)
    delta = abs(yb - ya)
    if ratio < float_info.min:
        # A weight smaller than a subnormal can still give a finite
        # increment when multiplied by a large intensity.
        n, ne = frexp(span)
        d, de = frexp(b - a)
        v, ve = frexp(delta)
        return min(ya, yb) + ldexp(v * (n/d), ve + ne - de)
    return min(ya, yb) + ratio * delta


def _at(x: tuple[float, ...], y: tuple[float, ...], value: float) -> float:
    """Interpolate only inside the known source/table domain."""
    i = min(len(x) - 2, bisect_right(x, value) - 1)
    return _lerp(x[i], x[i + 1], y[i], y[i + 1], value)


def point_let_image_range(
    *, energy: tuple[float, ...], table_energy: tuple[float, ...], table_let: tuple[float, ...],
) -> tuple[float, float] | None:
    """Min/max LET on the positive-width intersection (None if empty)."""
    _validate_axes(energy, table_energy, table_let)
    low, high = max(energy[0], table_energy[0]), min(energy[-1], table_energy[-1])
    if low >= high:
        return None
    inside = table_let[bisect_right(table_energy, low):bisect_left(table_energy, high)]
    extrema = (_at(table_energy, table_let, low), *inside, _at(table_energy, table_let, high))
    return min(extrema), max(extrema)


def _area(width: float, ya: float, yb: float, span: float = 1., whole: float = 1.) -> float:
    # width * (ya+yb)/2 * span/whole. Split exponents before multiplying:
    # even if the band fraction or mean density underflows in isolation,
    # the actual count can be representable (and the reverse for overflow).
    lo, hi = min(ya, yb), max(ya, yb)
    if hi == 0:
        return 0.
    h, he = frexp(hi)
    w, we = frexp(width)
    n, ne = frexp(span)
    d, de = frexp(whole)
    mean_scaled = 0.5 * (h + ldexp(lo, -he))
    try:
        return ldexp(w * mean_scaled * (n / d), we + he + ne - de)
    except OverflowError as exc:
        raise ValueError("Source integral exceeds finite representation.") from exc


def _sum(terms: list[float] | tuple[float, ...]) -> float:
    try:
        return fsum(terms)
    except OverflowError as exc:
        raise ValueError("Source integral exceeds finite representation.") from exc


@dataclass(frozen=True)
class PointLetMapping:
    """Counts (or rates); no observation-time or angle factor introduced."""

    counts: tuple[float, ...]
    source_integral: float
    supported_integral: float
    outside_table_integral: float
    below_let_integral: float
    above_let_integral: float

    @property
    def mapped_integral(self) -> float:
        return _sum(self.counts)


def _deposit_clipped_crossings(
    buckets: list[list[float]], edges: tuple[float, ...], a: float, b: float, ja: float, jb: float,
    t0: float, t1: float, l0: float, l1: float,
) -> None:
    """Split using the actual parent Si segment, not rounded LET at a/b.

    Called only at LET-window/bin boundaries on a clipped Si segment. Exact
    ratios there prevent artificial plateaus when a source knot falls within
    one LET ulp of an edge, and do not round a sub-ulp energy root to a bin
    endpoint. Only crossed edges are visited.
    """
    a_, b_, t0_, t1_, l0_, l1_ = map(Fraction, (a, b, t0, t1, l0, l1))
    slope = (l1_ - l0_) / (t1_ - t0_)
    low, high = l0_ + (a_ - t0_) * slope, l0_ + (b_ - t0_) * slope
    if low > high:
        low, high, ja, jb = high, low, jb, ja
    first, stop = bisect_right(edges, low), bisect_left(edges, high)
    cuts = (*map(Fraction, edges[first:stop]), high)
    density0, density1 = Fraction(ja), Fraction(jb)
    previous, jl = low, density0
    for dest, right in enumerate(cuts, start=first):
        jr = density0 + (density1 - density0) * (right - low) / (high - low)
        count = (b_ - a_) * (right - previous) / (high - low) * (jl + jr) / 2
        try:
            buckets[dest].append(float(count))
        except OverflowError as exc:
            raise ValueError("Source integral exceeds finite representation.") from exc
        previous, jl = right, jr


def map_point_source_to_let(
    *, energy: tuple[float, ...], ordinates: tuple[float, ...],
    table_energy: tuple[float, ...], table_let: tuple[float, ...], let_edges: tuple[float, ...],
) -> PointLetMapping:
    """Integrate j(E)dE on all preimages of each supplied LET interval.

    Bins are left-closed/right-open, apart from the included final upper
    edge. This matters for constant-LET segments, which carry finite mass.
    The point source covers [energy[0], energy[-1]], not implicit bin edges.
    Inputs outside the source domain carry no assigned measure. Represented
    source outside the Si table and outside the LET window are counted in
    separate ledgers, directly (not by subtracting nearly equal totals).
    """
    _validate(ordinates, "Point-source ordinates")
    if len(energy) != len(ordinates):
        raise ValueError("Source energy and ordinate lengths must match.")
    return _map_segments_to_let(
        energy, ordinates[:-1], ordinates[1:], table_energy, table_let, let_edges,
    )


def map_binned_source_to_let(
    *, energy_edges: tuple[float, ...], ordinates: tuple[float, ...],
    table_energy: tuple[float, ...], table_let: tuple[float, ...], let_edges: tuple[float, ...],
) -> PointLetMapping:
    """Integrate bin-average densities, preserving jumps at source edges."""
    _validate(ordinates, "Bin-average ordinates")
    if len(energy_edges) != len(ordinates) + 1:
        raise ValueError("Bin-average input requires one more energy edge than ordinates.")
    return _map_segments_to_let(
        energy_edges, ordinates, ordinates, table_energy, table_let, let_edges,
    )


def _map_segments_to_let(
    energy: tuple[float, ...], left_y: tuple[float, ...], right_y: tuple[float, ...],
    table_energy: tuple[float, ...], table_let: tuple[float, ...], let_edges: tuple[float, ...],
) -> PointLetMapping:
    """Integrate each linear source interval against all overlapping Si branches."""
    _validate_axes(energy, table_energy, table_let)
    _validate(let_edges, "LET bin edges", ordered=True)

    n = len(let_edges) - 1
    # Number each destination from 0 to n+1: below, ordinary bins, above.
    buckets: list[list[float]] = [[] for _ in range(n + 2)]
    outside: list[float] = []
    supported: list[float] = []
    source = _sum([_area(b-a, ya, yb) for a, b, ya, yb
                   in zip(energy[:-1], energy[1:], left_y, right_y, strict=True)])
    inner_si = table_energy[bisect_right(table_energy, energy[0]):bisect_left(table_energy, energy[-1])]
    knots = sorted(set(energy).union(inner_si))
    for a, b in zip(knots, knots[1:]):
        # All original source knots and table bounds/turning points are
        # included. On every resulting interval both functions are linear.
        # Both endpoints belong to this same source interval, including
        # when b coincides with a jump to a different bin-average density.
        i = bisect_right(energy, a) - 1
        ja = _lerp(energy[i], energy[i + 1], left_y[i], right_y[i], a)
        jb = _lerp(energy[i], energy[i + 1], left_y[i], right_y[i], b)
        amount = _area(b - a, ja, jb)
        if a < table_energy[0] or b > table_energy[-1]:
            outside.append(amount)
            continue
        supported.append(amount)
        t = bisect_right(table_energy, a) - 1
        t0, t1, l0, l1 = table_energy[t], table_energy[t+1], table_let[t], table_let[t+1]
        if l0 == l1:
            dest = n if l0 == let_edges[-1] else bisect_right(let_edges, l0)
            buckets[dest].append(amount)
            continue
        la, lb = _lerp(t0, t1, l0, l1, a), _lerp(t0, t1, l0, l1, b)
        if (a, b) != (t0, t1):
            low, high = min(la, lb), max(la, lb)
            # If no edge lies even in the roundoff margin of this image,
            # the entire measure belongs to one bin, no roots required.
            guard = 4 * ulp(max(l0, l1))
            dest = bisect_left(let_edges, low - guard)
            if dest == len(let_edges) or let_edges[dest] > high + guard:
                buckets[dest].append(amount)
            else:
                _deposit_clipped_crossings(buckets, let_edges, a, b, ja, jb, t0, t1, l0, l1)
            continue
        if la > lb:
            la, lb, ja, jb = lb, la, jb, ja
        # Work in the segment's local coordinate. Rounding roots back to an
        # absolute E (or binning by a midpoint LET) would lose subintervals
        # for neighbouring floating-point energies/LET edges. Under this
        # affine change of variable dE = (b-a)/(lb-la) dL in magnitude.
        first = bisect_right(let_edges, la)
        stop = bisect_left(let_edges, lb)
        left, jl = la, ja
        for dest, right in enumerate((*let_edges[first:stop], lb), start=first):
            jr = _lerp(la, lb, ja, jb, right)
            buckets[dest].append(_area(b - a, jl, jr, right - left, lb - la))
            left, jl = right, jr

    sums = tuple(_sum(parts) for parts in buckets)
    result = PointLetMapping(sums[1:-1], source, _sum(supported), _sum(outside), sums[0], sums[-1])
    for expected, observed in (
        (result.source_integral, _sum((result.outside_table_integral, result.supported_integral))),
        (result.supported_integral, _sum((result.mapped_integral, sums[0], sums[-1]))),
    ):
        if not isclose(expected, observed, rel_tol=2e-12, abs_tol=8 * ulp(expected)):
            raise ValueError("Energy to LET count balance failed.")
    return result
