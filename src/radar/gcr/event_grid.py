"""Bounded opt-in per-ion grids for the declared annual-step GCR timeline.

Plans insert annual-lag brackets before optional cutoff refinement. The source formulae, mission
timeline and default grids remain unchanged. Discovery is cached by literal
A/Z and energy bounds within a mission plan, never repeated for every month.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from math import isfinite
from typing import Final

from radar.core.spectra import TransformationStep
from radar.gcr.cutoff_grid import CutoffGrid
from radar.gcr.lag_boundaries import (
    OstLagBoundarySearch, augment_energy_grid_with_lag_boundaries, find_ost_lag_boundaries,
)
from radar.gcr.parameters import GcrIonParameters, get_ost_gcr_ion_parameters
from radar.solar_activity.model import MissionSolarActivity

# Discovery counts every annual crossing, even when several insert the
# same nodes. Allow a full ten-year, 92-species mission across both solar
# polarities. Independent per-ratio and final node-month caps still apply.
MAX_EVENT_GRID_COORDINATE_EVALUATIONS: Final[int] = 2_000_000
MAX_EVENT_GRID_CANDIDATES: Final[int] = 32_768
MAX_EVENT_GRID_COORDINATE_EVALUATIONS_PER_MASS_TO_CHARGE: Final[int] = 100000
MAX_EVENT_GRID_CANDIDATES_PER_MASS_TO_CHARGE: Final[int] = 4096
MAX_EVENT_GRID_NODES_PER_ION: Final[int] = 8192
MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS: Final[int] = 10000000
EVENT_GRID_TRACE_NAME: Final[str] = "ost_gcr_lag_boundary_grid"
EVENT_GRID_POLICY: Final[str] = "annual_wlag_crossing_bracket_union"


def encoded_grid(nodes: tuple[float, ...]) -> str:
    return json.dumps(list(nodes), separators=(",", ":"), allow_nan=False)


def grid_sha256(nodes: tuple[float, ...]) -> str:
    return hashlib.sha256(encoded_grid(nodes).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OstIonEventGrid:
    symbol: str
    energy_grid_mev_per_nucleon: tuple[float, ...]
    transformation: TransformationStep


@dataclass(frozen=True)
class OstEventGridPlan:
    ions: tuple[OstIonEventGrid, ...]
    unique_mass_to_charge_count: int
    coordinate_evaluations: int
    annual_crossing_candidates: int
    source_point_evaluations: int


def _validate_base_grid(base_grid: tuple[float, ...]) -> None:
    if not isinstance(base_grid, tuple) or len(base_grid) < 2:
        raise ValueError("Event-aware GCR requires an immutable grid with at least two points.")
    try:
        invalid = any(isinstance(e, bool) or not isfinite(e) or e <= 0 for e in base_grid)
    except (OverflowError, TypeError):
        invalid = True
    if invalid or any(a >= b for a, b in zip(base_grid, base_grid[1:])):
        raise ValueError("Event-aware GCR needs finite positive strictly increasing source energies.")
    if len(base_grid) > MAX_EVENT_GRID_NODES_PER_ION:
        raise ValueError("Event-aware GCR base grid exceeds the per-ion node budget.")


def validate_event_grid_inputs(
    base_grid: tuple[float, ...], symbols: tuple[str, ...],
    *, proton_energy_grid_mev: tuple[float, ...] | None = None,
) -> tuple[GcrIonParameters, ...]:
    _validate_base_grid(base_grid)
    if proton_energy_grid_mev is not None:
        _validate_base_grid(proton_energy_grid_mev)
    parameters = get_ost_gcr_ion_parameters()
    if (not isinstance(symbols, tuple) or not symbols
            or any(not isinstance(s, str) or s not in parameters for s in symbols)
            or len(set(symbols)) != len(symbols)):
        raise ValueError("Event-aware GCR requires nonempty, unique, known ion symbols.")
    return tuple(parameters[s] for s in symbols)


def build_ost_event_grid_plan(
    *, base_grid: tuple[float, ...], symbols: tuple[str, ...], solar_activity: MissionSolarActivity,
    proton_energy_grid_mev: tuple[float, ...] | None = None,
    cutoff_grid: CutoffGrid | None = None,
) -> OstEventGridPlan:
    """Reserve every ion's lag brackets before probing the monthly cutoff.

    Hard budgets bound discovery and the later number of ion/energy/month
    output source points. Exhaustion raises; no truncated roster or partial plan is
    returned. A subset remains a diagnostic subset under the model's existing
    whole-roster contract, applied only after assembling all requested ions.
    """
    parameters = validate_event_grid_inputs(base_grid, symbols, proton_energy_grid_mev=proton_energy_grid_mev)
    if not isinstance(solar_activity, MissionSolarActivity):
        raise ValueError("Event-aware GCR requires an explicit full mission solar timeline.")
    grids = dict.fromkeys(symbols, base_grid)
    if proton_energy_grid_mev is not None and "H" in grids:
        grids["H"] = proton_energy_grid_mev
    points_per_month = sum(map(len, grids.values()))
    if points_per_month * solar_activity.mission_month_count > MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS:
        raise ValueError("Event-aware GCR base source-point budget exceeded before discovery.")
    searches: dict[tuple[float, float, float], OstLagBoundarySearch] = {}
    ions: list[OstIonEventGrid] = []
    evaluations = candidates = source_points = 0
    for parameter in parameters:
        grid = grids[parameter.symbol]
        ratio = parameter.mass_to_charge
        key = (ratio, grid[0], grid[-1])
        if key not in searches:
            remaining_evaluations = MAX_EVENT_GRID_COORDINATE_EVALUATIONS - evaluations
            remaining_candidates = MAX_EVENT_GRID_CANDIDATES - candidates
            if remaining_evaluations <= 0 or remaining_candidates <= 0:
                raise ValueError("Event-aware GCR global boundary-search budget exhausted.")
            search = find_ost_lag_boundaries(
                solar_activity=solar_activity, literal_mass_to_charge=ratio,
                energy_bounds_mev_per_nucleon=(grid[0], grid[-1]),
                max_coordinate_evaluations=min(remaining_evaluations, MAX_EVENT_GRID_COORDINATE_EVALUATIONS_PER_MASS_TO_CHARGE),
                max_candidates=min(remaining_candidates, MAX_EVENT_GRID_CANDIDATES_PER_MASS_TO_CHARGE),
            )
            searches[key] = search
            evaluations += search.coordinate_evaluations
            candidates += search.annual_crossing_candidates
        search = searches[key]
        nodes = augment_energy_grid_with_lag_boundaries(grid, search)
        if len(nodes) > MAX_EVENT_GRID_NODES_PER_ION:
            raise ValueError("Event-aware GCR final grid exceeds the per-ion node budget.")
        source_points += len(nodes) * solar_activity.mission_month_count
        if source_points > MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS:
            raise ValueError("Event-aware GCR source-point budget exceeded before source evaluation.")
        guards = tuple(sorted({e for event in search.boundaries for e in
                               (event.left_energy_mev_per_nucleon, event.right_energy_mev_per_nucleon)}))
        trace = TransformationStep(EVENT_GRID_TRACE_NAME, "1", (
            ("policy", EVENT_GRID_POLICY),
            ("base_node_count", str(len(grid))),
            ("final_node_count", str(len(nodes))),
            ("annual_crossing_event_count", str(len(search.boundaries))),
            ("annual_crossing_candidate_count", str(search.annual_crossing_candidates)),
            ("inserted_guard_node_count", str(len(nodes) - len(grid))),
            ("guard_node_count", str(len(guards))),
            ("source_timeline_policy", solar_activity.monthly_policy),
            ("source_month_count", str(solar_activity.mission_month_count)),
            ("literal_source_mass_to_charge", repr(ratio)),
            ("base_grid_sha256", grid_sha256(grid)),
            ("guard_grid_sha256", grid_sha256(guards)),
            ("guard_energies_mev_per_nucleon", encoded_grid(guards)),
            ("non_adjacent_bracket_count", str(sum(not e.adjacent_energy_floats for e in search.boundaries))),
            ("max_bracket_relative_width", repr(max((e.width_mev_per_nucleon / e.left_energy_mev_per_nucleon
                                                     for e in search.boundaries), default=0.))),
            ("floating_guard_policy", "verified_production_predicate_sides_local_neighbour_audit"),
            ("solar_timeline_changed", "false"),
            ("source_formula_re_evaluation", "every_month_at_every_union_node"),
            ("physical_qualification", "not_established_by_grid_enrichment"),
        ))
        ions.append(OstIonEventGrid(parameter.symbol, nodes, trace))
    unique_ratios = len({p.mass_to_charge for p in parameters})
    plan = OstEventGridPlan(tuple(ions), unique_ratios, evaluations, candidates, source_points)
    if cutoff_grid is None:
        return plan
    return _with_cutoff(plan, cutoff_grid, solar_activity)


def _with_cutoff(
    plan: OstEventGridPlan, cutoff_grid: CutoffGrid, solar: MissionSolarActivity,
) -> OstEventGridPlan:
    """Reserve every original node first; the choice must not depend on ion order."""
    params = get_ost_gcr_ion_parameters()
    for compact in (False, True):
        grids = [
            cutoff_grid.refine(params[ion.symbol], ion.energy_grid_mev_per_nucleon, solar,
                               compact=compact)
            for ion in plan.ions
        ]
        points = sum(map(len, grids)) * solar.mission_month_count
        if (points <= MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS
                and max(map(len, grids)) <= MAX_EVENT_GRID_NODES_PER_ION):
            break
    else:
        raise ValueError("GCR cutoff refinement exceeds the mission grid budget.")

    ions = []
    for ion, nodes in zip(plan.ions, grids, strict=True):
        fields = dict(ion.transformation.parameters)
        fields.update(
            final_node_count=str(len(nodes)),
            cutoff_policy="monthly_access_cosine_v1",
            cutoff_compact=str(compact and ion.symbol != "H").lower(),
            cutoff_inserted_node_count=str(len(nodes) - len(ion.energy_grid_mev_per_nucleon)),
            cutoff_final_grid_sha256=grid_sha256(nodes),
        )
        trace = replace(ion.transformation, parameters=tuple(fields.items()))
        ions.append(OstIonEventGrid(ion.symbol, nodes, trace))
    return replace(plan, ions=tuple(ions), source_point_evaluations=points)
