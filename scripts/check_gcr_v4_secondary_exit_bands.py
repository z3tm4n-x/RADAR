"""Fold the real v4 secondary response on explicitly nested exit-energy edges.

All layouts use the same source, incident quadrature, and frozen depth geometry
as the standard 161/321-bin run. Only within supported data; changing the width
of an exit bin may change the kernel's whole-bin attenuation coverage decision.
These broad bands are a diagnostic of the operator, not reference physics.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from hashlib import sha256
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
from time import perf_counter
from typing import Any

from check_gcr_v4_proton_density import WINDOW, sources
from check_gcr_v4_secondary_pilot import CASE
from check_gcr_v4_secondary_source_grid import DIGESTS, LIMIT
from radar.core.types import AssessmentMode
from radar.shielding import proton_al_secondary as inner
from radar.shielding import proton_incident_panels as panels
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import load_normative_shielding_tables
from radar.validation.report_io import write_new_json_report

E_SHA = "e4ae6d4e92480bc95e22b1683447ef017c8e5241ba60ac0dc445138fba533cd7"
BAND_EDGES = (1.0, 3.0, 10.0, 30.0, 100.0, 200.0, 300.0, 1000.0, WINDOW[1])


def _digest(obj: object) -> str:
    return sha256(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def split_edges(edges: Sequence[float]) -> tuple[float, ...]:
    if len(edges) < 2 or any(
        type(e) not in (int, float) or not isfinite(e) or e <= 0 for e in edges
    ):
        raise ValueError("At least two positive finite edges required.")
    result = [edges[0]]
    for lo, hi in zip(edges, edges[1:]):
        mid = sqrt(lo) * sqrt(hi)
        if not lo < mid < hi:
            raise ValueError("Expected strictly ordered, splittable energy bins.")
        result.extend((mid, hi))
    return tuple(result)


def _source_weights(plan: Sequence[panels._Panel]) -> dict[float, float]:
    """Same linear source evaluated in normalized panel coordinates as the public wrapper."""
    contributions: dict[float, list[float]] = {}
    for p in plan:
        ((left, right),) = p.endpoints
        for energy, fraction, weight in p.samples:
            contributions.setdefault(energy, []).append(
                weight * ((1 - fraction) * left + fraction * right)
            )
    return {e: fsum(terms) for e, terms in sorted(contributions.items())}


def _fold(
    weights: dict[float, float],
    edges: tuple[float, ...],
    response: Callable[
        [float, tuple[float, ...], tuple[float, ...]], inner._SingleIncidentResponse
    ],
) -> tuple[tuple[float, ...], dict[str, int]]:
    centers = split_edges(edges)[1::2]
    cells: list[list[float]] = [[] for _ in centers]
    counters = dict(
        vector_responses=0,
        production_depth_samples=0,
        entrance_responses_with_missing_attenuation=0,
        unsupported_birth_range_mappings=0,
        entrance_responses_stopping_below_range_table=0,
    )
    for energy, weight in weights.items():
        if not isfinite(weight) or weight < 0:
            raise ValueError("Invalid source quadrature weight.")
        r = response(energy, centers, edges)
        if len(r.counts) != len(centers) or any(not isfinite(y) or y < 0 for y in r.counts):
            raise ValueError("Incomplete or invalid explicit-bin response.")
        counters["vector_responses"] += 1
        counters["production_depth_samples"] += r.production_samples
        counters["entrance_responses_with_missing_attenuation"] += r.attenuation_missing
        counters["unsupported_birth_range_mappings"] += r.range_domain_mappings
        counters["entrance_responses_stopping_below_range_table"] += r.stopped_below_range_support
        for cell, value in zip(cells, r.counts, strict=True):
            cell.append(weight * value)
    return tuple(fsum(cell) for cell in cells), counters


def attenuation_partition_spot() -> dict[str, Any]:
    """Local source-rate test at one physical production energy and depth.

    Compare real parent and child mappings, then give children the parent's
    coverage flag *for this diagnostic only*. This estimates neither missing
    attenuation nor the size of the effect in the full orbital integral.
    """
    t = load_normative_shielding_tables()
    stop, kernel = t.proton_al_range, t.secondary_proton_kernel
    xs = kernel.nonelastic_cross_section
    if xs is None:
        raise ValueError("MT3 is required for the coverage-switch control.")
    optical = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=xs
    )
    products = inner._active_secondary_products_at_incident_energy(
        kernel=kernel, incident_energy_mev=190.0
    )
    if not products:
        raise ValueError("No reactions at the chosen production energy.")

    def mappings(edges: tuple[float, ...]) -> tuple[inner._SecondaryExitMapping, ...]:
        r = inner._secondary_exit_mappings(
            output_centers_mev=split_edges(edges)[1::2],
            output_edges_mev=edges,
            residual_thickness_g_cm2=0.5,
            stopping_table=stop,
            cross_section_table=xs,
        )
        if r.range_domain_bins or len(r.mappings) != len(edges) - 1:
            raise ValueError("Spot control is outside the stopping-table coverage.")
        return r.mappings

    def density(m: inner._SecondaryExitMapping) -> float:
        return inner._integrated_secondary_source_to_exit_per_g_cm2(
            active_products=products,
            nonelastic_cross_section=xs,
            optical_depth_table=optical,
            mapping=m,
            stopping_table=stop,
            reuse_birth_survival_partition=True,
        )

    edges = (100.0, 200.0)
    (parent,) = mappings(edges)
    children = mappings(split_edges(edges))
    flags = tuple(m.attenuation_supported for m in children)
    if parent.attenuation_supported or flags != (True, False):
        raise ValueError("Unexpected whole-bin MT3 decisions.")
    broad = density(parent)
    split = fsum(density(m) for m in children)
    forced = fsum(
        density(replace(m, attenuation_supported=parent.attenuation_supported)) for m in children
    )
    if not broad > 0.0 or not split > 0.0:
        raise ValueError("Missing signal in attenuation diagnostic.")
    return {
        "schema": "radar.gcr-v4-explicit-exit-bands.coverage-spot.v1",
        "incident_at_production_mev": 190.0,
        "residual_g_cm2": 0.5,
        "exit_edges_mev": edges,
        "child_edges_mev": split_edges(edges),
        "parent_attenuation_supported": parent.attenuation_supported,
        "children_attenuation_supported": flags,
        "unit": "(g/cm2)^-1 per primary at production depth",
        "parent": broad,
        "sum_children": split,
        "sum_children_with_parent_flag": forced,
        "relative_children_vs_parent": (split - broad) / broad,
        "relative_children_parent_flag_vs_parent": (forced - broad) / broad,
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "orbital_fluence_calculated": False,
        "used_for_full_transport": False,
    }


def run(*, preflight: bool = False, cost_only: bool = False) -> dict[str, Any]:
    t = load_normative_shielding_tables()
    kernel, stop = t.secondary_proton_kernel, t.proton_al_range
    cross = kernel.nonelastic_cross_section
    if (
        cross is None
        or cross.incident_energy_support is None
        or cross.incident_energy_support.maximum_mev != 200.0
    ):
        raise ValueError("Pilot requires the original upper limit of MT3.")
    source = sources(4)["LEO", AssessmentMode.CUMULATIVE]
    if _digest((source.x, source.y)) != DIGESTS[1] or len(source.x) != 321:
        raise ValueError("Not the pinned fine source.")
    knots = inner._active_cell_incident_energy_knots(kernel=kernel, stopping_table=stop)
    boundaries = inner._point_source_quadrature_boundaries(
        source_nodes=source.x, incident_energy_knots=knots, stopping_table=stop, thickness_g_cm2=1.0
    )
    plan, _ = panels._prepare_panels(
        (source,),
        boundaries,
        stop,
        kernel,
        1.0,
        panels.IncidentPanelQuadrature(subdivisions=1, max_response_evaluations=LIMIT),
    )
    weights = _source_weights(plan)
    if len(weights) != LIMIT or _digest(tuple(weights)) != E_SHA:
        raise ValueError("Unexpected incident quadrature; no transport evaluated.")
    split = split_edges(BAND_EDGES)
    layouts = dict(
        standard161=log_bin_edges_from_centers(source.x[::2]),
        standard321=log_bin_edges_from_centers(source.x),
        broad=BAND_EDGES,
        nested=split,
    )
    depth = {
        k: inner._prepare_exit_depth_partition(
            output_edges_mev=edge,
            thickness_g_cm2=1.0,
            stopping_table=stop,
            kernel=kernel,
            options=inner.DepthCrossingQuadrature(),
        )
        for k, edge in layouts.items()
    }
    if not all(
        depth[k].budget_exceeded and not depth[k].knots_g_cm2
        for k in ("standard161", "standard321")
    ):
        raise ValueError("Standard output no longer uses the pinned common depth fallback.")
    # Freeze the standard outputs' actual depth geometry, even if a future
    # small explicit layout has a cheap available crossing partition.
    optical = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=cross
    )

    def response(
        e: float, centers: tuple[float, ...], edges: tuple[float, ...]
    ) -> inner._SingleIncidentResponse:
        return inner._single_incident_secondary_response(
            entrance_energy_mev=e,
            output_centers_mev=centers,
            output_edges_mev=edges,
            thickness_g_cm2=1.0,
            depth_steps=24,
            survival_integration_steps=64,
            stopping_table=stop,
            kernel=kernel,
            optical_depth_table=optical,
            incident_energy_knots=knots,
            exit_depth_knots_g_cm2=depth["standard321"].knots_g_cm2,
            reuse_birth_survival_partition=True,
        )

    report: dict[str, Any] = {
        "schema": "radar.gcr-v4-explicit-exit-bands.v1",
        "baseline_code": "4821e52",
        "case": CASE,
        "source_xy_sha256": DIGESTS[1],
        "source_nodes": len(source.x),
        "incident_nodes_sha256": E_SHA,
        "incident_panel_class_counts": dict(Counter(p.classification for p in plan)),
        "depth_steps": 24,
        "survival_steps": 64,
        "shield_g_cm2": 1.0,
        "common_window_mev": WINDOW,
        "depth_policy": "standard_shared_legacy_frozen_no_additional_crossings",
        "depth_partition_preflight": {
            k: dict(budget_exceeded=d.budget_exceeded, extra_knots=len(d.knots_g_cm2))
            for k, d in depth.items()
        },
        "band_edges_mev": BAND_EDGES,
        "split_edges_mev": split,
        "unit": "cm^-2",
        "planned_vector_responses_per_layout": len(weights),
        "planned_energy_exit_cells_total": len(weights) * (len(BAND_EDGES) + len(split) - 2),
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "physical_accuracy_verified": False,
        "transport_evaluated": False,
        "omitted_reaction_contribution_unknown": True,
        # With monotonically increasing range, MT3 covers the whole birth/exit
        # bin iff residual thickness <= R(200)-R(hi), since all lower energies
        # here exceed the MT3 minimum. A negative value means never covered.
        "mt3_max_residual_g_cm2_by_upper_edge": {
            k: [stop.range_at_energy(200.0) - stop.range_at_energy(hi) for hi in layouts[k][1:]]
            for k in ("broad", "nested")
        },
    }
    if preflight:
        return report
    if cost_only:
        energies = tuple(weights)
        sampled = {energies[len(energies) * (2 * i + 1) // 16]: 1.0 for i in range(8)}
        started = perf_counter()
        for edge in (BAND_EDGES, split):
            _fold(sampled, edge, response)
        report["sampled_energies_per_layout"] = len(sampled)
        report["estimated_wall_s_not_upper_bound"] = (
            (perf_counter() - started) * len(weights) / len(sampled)
        )
        return report
    broad, diag_broad = _fold(weights, BAND_EDGES, response)
    nested, diag_nested = _fold(weights, split, response)
    if diag_broad["vector_responses"] != LIMIT or diag_nested["vector_responses"] != LIMIT:
        raise ValueError("Incomplete response evaluation.")
    paired = tuple(fsum(pair) for pair in zip(nested[::2], nested[1::2], strict=True))
    report.update(
        transport_evaluated=True,
        band_counts_cm_minus2=broad,
        split_counts_cm_minus2=nested,
        split_recombined_counts_cm_minus2=paired,
        diagnostics={"broad": diag_broad, "nested": diag_nested},
        broad_integral=fsum(broad),
        nested_integral=fsum(nested),
        normalized_l1=fsum(abs(a - b) for a, b in zip(broad, paired, strict=True)) / fsum(broad),
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--cost-only", action="store_true")
    group.add_argument("--spot-only", action="store_true", help=attenuation_partition_spot.__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.output is not None and args.output.exists():
        cli.error("Choose an unused output path.")
    data = (
        attenuation_partition_spot()
        if args.spot_only
        else run(preflight=args.preflight, cost_only=args.cost_only)
    )
    if args.output is not None:
        write_new_json_report(args.output, data)
    print(json.dumps(data, indent=2, allow_nan=False))
