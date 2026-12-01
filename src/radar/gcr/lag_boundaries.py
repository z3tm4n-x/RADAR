"""Optional event discovery for the implemented annual-step OST solar timeline.

These are discontinuities of RADAR's declared synthetic timeline, not newly
observed physical energy thresholds. No source grid or solar policy is changed.
Returned brackets use the actual floating-point production delay predicate;
their two limits must not be collapsed into one interpolated source ordinate.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import floor, inf, isfinite, nextafter
from numbers import Real
from typing import Final

from radar.gcr.components import OST_DELAY_TAU_EXPONENT
from radar.gcr.model import (
    OST_GCR_TAU_WOLF_LAG_MONTHS, ost_gcr_delay_months_for_timeline_energy,
)
from radar.solar_activity.model import (
    MONTHS_PER_YEAR, MissionSolarActivity, OST_G1_ANNUAL_STEP_MONTHLY_POLICY,
)

LOCAL_FLOAT_GUARD_STABLE_COUNT: Final[int] = 8
MAX_LOCAL_FLOAT_GUARD_STEPS: Final[int] = 256


@dataclass(frozen=True)
class OstLagBoundary:
    mission_month_index: int
    annual_boundary_month_coordinate: int
    left_energy_mev_per_nucleon: float
    right_energy_mev_per_nucleon: float
    left_wolf_number: float
    right_wolf_number: float
    local_predicate_monotonic: bool

    @property
    def width_mev_per_nucleon(self) -> float:
        return self.right_energy_mev_per_nucleon - self.left_energy_mev_per_nucleon

    @property
    def adjacent_energy_floats(self) -> bool:
        return nextafter(self.left_energy_mev_per_nucleon, inf) == self.right_energy_mev_per_nucleon


@dataclass(frozen=True)
class OstLagBoundarySearch:
    energy_bounds_mev_per_nucleon: tuple[float, float]
    literal_mass_to_charge: float
    mission_month_indices: tuple[int, ...]
    boundaries: tuple[OstLagBoundary, ...]
    coordinate_evaluations: int
    annual_crossing_candidates: int
    solar_timeline_policy: str = field(default=OST_G1_ANNUAL_STEP_MONTHLY_POLICY, init=False)
    normative_export_allowed: bool = field(default=False, init=False)


def _positive(value: float, name: str) -> None:
    try:
        invalid = isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0
    except OverflowError:
        invalid = True
    if invalid:
        raise ValueError(f"{name} must be finite and positive, not bool.")


def _budget(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer budget.")


def _floating_bracket(
    predicate: Callable[[float], bool], lower: float, upper: float,
) -> tuple[float, float, bool]:
    """Bracket the real predicate, with a bounded local floating-order audit.

    Mathematical monotonicity does not guarantee bitwise monotonicity. Check
    representable neighbours on each side, doubling from eight to at most 256
    steps until eight outer values have the proper side. A local reversal
    retains the entire verified guard interval, never a fictional exact root.
    This local audit is not a proof of global floating-point monotonicity.
    """
    if predicate(lower) or not predicate(upper):
        raise ValueError("An ordered false/true production-predicate bracket is required.")
    lo, hi = lower, upper
    while nextafter(lo, inf) != hi:
        mid = lo + (hi - lo) / 2
        if not lo < mid < hi:
            raise ValueError("Production lag crossing cannot be resolved as a float bracket.")
        if predicate(mid):
            hi = mid
        else:
            lo = mid
    guards = {lo, hi}
    left, right = lo, hi
    covered = 0
    extent = LOCAL_FLOAT_GUARD_STABLE_COUNT
    while extent <= MAX_LOCAL_FLOAT_GUARD_STEPS:
        for _ in range(covered, extent):
            left, right = nextafter(left, -inf), nextafter(right, inf)
            if lower <= left:
                guards.add(left)
            if right <= upper:
                guards.add(right)
        covered = extent
        nodes = sorted(guards)
        states = [predicate(node) for node in nodes]
        monotonic = not any(a and not b for a, b in zip(states, states[1:]))
        if not states[0] and states[-1]:
            if monotonic:
                first_true = states.index(True)
                return nodes[first_true - 1], nodes[first_true], True
            width = LOCAL_FLOAT_GUARD_STABLE_COUNT
            left_verified = not any(states[:width])
            right_verified = all(states[-width:])
            if left_verified and right_verified:
                return nodes[0], nodes[-1], False
        extent *= 2
    raise ValueError("Production lag local float guard budget exhausted without verified sides.")


def find_ost_lag_boundaries(
    *, solar_activity: MissionSolarActivity, literal_mass_to_charge: float,
    energy_bounds_mev_per_nucleon: tuple[float, float],
    mission_month_indices: tuple[int, ...] | None = None,
    max_candidates: int = 4096, max_coordinate_evaluations: int = 100000,
) -> OstLagBoundarySearch:
    """Find annual W(t-delay(E)) changes for explicitly selected mission months.

    OST V.8--V.9 gives positive-weighted R^-0.10 and R^-0.45 when |tau|<=1,
    so delay decreases with energy. Actual evaluation remains delegated to the
    production function. The annual step is an application policy, not an OST
    prescription. Empty month selections are invalid; zero actual events is a
    legitimate result and never a convergence/physical qualification PASS.
    """
    _positive(literal_mass_to_charge, "Literal source A/Z")
    _budget(max_candidates, "Candidate")
    _budget(max_coordinate_evaluations, "Coordinate evaluation")
    if not isinstance(energy_bounds_mev_per_nucleon, tuple) or len(energy_bounds_mev_per_nucleon) != 2:
        raise ValueError("Exactly two immutable source energy bounds are required.")
    lower, upper = energy_bounds_mev_per_nucleon
    _positive(lower, "Lower source energy")
    _positive(upper, "Upper source energy")
    if lower >= upper:
        raise ValueError("Source energy bounds must be strictly increasing.")
    if (not isinstance(solar_activity, MissionSolarActivity)
            or solar_activity.monthly_policy != OST_G1_ANNUAL_STEP_MONTHLY_POLICY
            or solar_activity.reference_start_month != 1):
        raise ValueError("Only the declared January-anchored annual-step production policy is supported.")
    months = (tuple(range(solar_activity.mission_month_count)) if mission_month_indices is None
              else mission_month_indices)
    if (not isinstance(months, tuple) or not months
            or any(type(m) is not int or not 0 <= m < solar_activity.mission_month_count for m in months)
            or len(set(months)) != len(months)):
        raise ValueError("A nonempty unique tuple of valid mission month indices is required.")
    months = tuple(sorted(months))
    evaluations = candidates = 0
    events: list[OstLagBoundary] = []
    for month in months:
        # Production tau uses W(t-16), current-cycle extrema and exponent 0.2.
        wolf_tau = solar_activity.wolf_number_at_mission_month_coordinate(
            month + .5 - OST_GCR_TAU_WOLF_LAG_MONTHS,
        )
        if (solar_activity.wolf_max <= 0 or solar_activity.wolf_max <= solar_activity.wolf_min
                or not solar_activity.wolf_min <= wolf_tau <= solar_activity.wolf_max):
            raise ValueError("Production tau assumptions do not establish monotone positive-weighted delay.")
        tau_magnitude = ((wolf_tau - solar_activity.wolf_min) / solar_activity.wolf_max) ** OST_DELAY_TAU_EXPONENT
        if not 0 <= tau_magnitude <= 1:
            raise ValueError("The |tau|<=1 monotonic-delay assumption failed.")
        cache: dict[float, float] = {}

        def coordinate(energy: float) -> float:
            nonlocal evaluations
            if energy not in cache:
                if evaluations >= max_coordinate_evaluations:
                    raise ValueError("Production lag coordinate evaluation budget exhausted; no partial result.")
                evaluations += 1
                value = month + .5 - ost_gcr_delay_months_for_timeline_energy(
                    solar_activity=solar_activity, mission_month_index=month,
                    energy_mev_per_nucleon=energy, mass_to_charge=literal_mass_to_charge,
                )
                if not isfinite(value):
                    raise ValueError("Production lag coordinate is not finite.")
                cache[energy] = value
            return cache[energy]

        c0, c1 = coordinate(lower), coordinate(upper)
        if c0 > c1:
            raise ValueError("Production lag coordinate is not ordered on the requested domain.")
        first, last = floor(c0 / MONTHS_PER_YEAR) + 1, floor(c1 / MONTHS_PER_YEAR)
        count = max(0, last - first + 1)
        if candidates + count > max_candidates:
            raise ValueError("Annual crossing candidate budget exhausted; no partial result.")
        candidates += count
        for year in range(first, last + 1):
            boundary = MONTHS_PER_YEAR * year
            before = solar_activity.wolf_number_at_mission_month_coordinate(boundary - .5)
            after = solar_activity.wolf_number_at_mission_month_coordinate(boundary + .5)
            if before == after:
                continue
            lo, hi, ordered = _floating_bracket(lambda e: coordinate(e) >= boundary, lower, upper)
            wl = solar_activity.wolf_number_at_mission_month_coordinate(coordinate(lo))
            wr = solar_activity.wolf_number_at_mission_month_coordinate(coordinate(hi))
            if wl != before or wr != after or wl == wr:
                raise ValueError("Verified crossing sides do not resolve exactly one annual Wolf change.")
            events.append(OstLagBoundary(month, boundary, lo, hi, wl, wr, ordered))
    return OstLagBoundarySearch((lower, upper), literal_mass_to_charge, months,
                                tuple(events), evaluations, candidates)


def augment_energy_grid_with_lag_boundaries(
    nodes: tuple[float, ...], search: OstLagBoundarySearch,
) -> tuple[float, ...]:
    """Opt-in node union; retain every original point and both exact endpoints.

    Both bracket values must subsequently be re-evaluated by the source model.
    This utility does not interpolate ordinates, smooth a jump or change defaults.
    """
    if not isinstance(nodes, tuple) or len(nodes) < 2 or not isinstance(search, OstLagBoundarySearch):
        raise ValueError("A nonempty immutable grid and typed search result are required.")
    for energy in nodes:
        _positive(energy, "Grid energy")
    if any(a >= b for a, b in zip(nodes, nodes[1:])):
        raise ValueError("Source grid must be strictly increasing.")
    if (nodes[0], nodes[-1]) != search.energy_bounds_mev_per_nucleon:
        raise ValueError("Grid endpoints must exactly match the searched finite domain.")
    extra: set[float] = set()
    for event in search.boundaries:
        if not isinstance(event, OstLagBoundary):
            raise ValueError("Typed boundary records are required.")
        lo, hi = event.left_energy_mev_per_nucleon, event.right_energy_mev_per_nucleon
        _positive(lo, "Left bracket energy")
        _positive(hi, "Right bracket energy")
        if not nodes[0] <= lo < hi <= nodes[-1]:
            raise ValueError("A discovered bracket is collapsed or escaped the source domain.")
        extra.update((lo, hi))
    return tuple(sorted(set(nodes) | extra))
