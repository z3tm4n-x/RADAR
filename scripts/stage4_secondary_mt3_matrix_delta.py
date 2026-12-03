"""Transfer only the split-MT3 change to the original 81-bin orbital matrix.

The exit-bin edges, source cell weights, GL4 depth plan and primary survival
are the same as in stage4_secondary_batch_operator. Changing the support test
cannot change a bin unless its birth interval crosses 200 MeV and overlaps
positive MF6 data. Fully supported parts and empty PDF support cancel exactly.
"""

from __future__ import annotations

import argparse
from functools import partial
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Any
from unittest.mock import patch

from stage4_secondary_batch_operator import SHIELDS, catalog, digest, prepare
from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.shielding import proton_al_secondary as inner
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, log_bin_edges_from_centers
from radar.validation.report_io import write_new_json_report
from radar.validation.secondary_mt3_partition import ProtonTransportTables, split_mt3_mapping

Row = dict[str, Any]


def affected_bins(
    edges: tuple[float, ...],
    d: float,
    stop: ProtonAlRangeEnergyTable,
    birth_max: float,
    mt3_max: float,
) -> dict[int, tuple[float, float]]:
    """Open residual-depth windows in g/cm²; endpoint-only contact has no mass."""
    if not isfinite(d) or not 0 < birth_max < mt3_max or d < 0:
        raise ValueError("This optimization needs the entire MF6 birth support inside MT3.")
    if (
        len(edges) < 2
        or not stop.energy_mev[0] <= edges[0] < edges[-1] <= stop.energy_mev[-1]
        or not all(b > a for a, b in zip(edges, edges[1:]))
    ):
        raise ValueError("Exit grid outside range support.")
    rb, rm = stop.range_at_energy(birth_max), stop.range_at_energy(mt3_max)
    wins = {}
    for j, (lo, hi) in enumerate(zip(edges, edges[1:])):
        a = max(0.0, rm - stop.range_at_energy(hi))
        b = min(d, rb - stop.range_at_energy(lo))
        if a < b:
            wins[j] = a, b
    return wins


def earliest_incident(k: inner.SecondaryProtonKernel, minimum_exit: float) -> float:
    """Conservative lower incident-energy cut: interpolation between adjacent PDFs is retained."""
    bound = float("inf")
    for p in k.products:
        for i, grid in enumerate(p.emitted_energy_mev_by_incident):
            if grid[-1] > minimum_exit and len(grid) > 1:
                # The next PDF can contribute already on the preceding incident interval.
                bound = min(bound, p.pdf_incident_energy_mev[max(0, i - 1)])
    return bound


def support(ts: ProtonTransportTables) -> tuple[float, float]:
    k = ts.secondary_proton_kernel
    xs = k.nonelastic_cross_section
    if xs is None or xs.incident_energy_support is None or len(k.products) != 10:
        raise ValueError("Unrecognised MT3 or MF6 inventory.")
    domain = xs.incident_energy_support
    bmax = max(grid[-1] for p in k.products for grid in p.emitted_energy_mev_by_incident)
    if not (
        domain.minimum_mev <= log_bin_edges_from_centers(OUT)[0]
        and domain.maximum_mev == 200.0
        and bmax == 185.8433
    ):
        raise ValueError("The fixed positive-emission and attenuation domains have changed.")
    return bmax, domain.maximum_mev


def response(
    ts: ProtonTransportTables,
    d: float,
    e: float,
    edges: tuple[float, ...],
    wins: dict[int, tuple[float, float]],
    cutoff: float,
    optical: inner._NonelasticOpticalDepthTable,
    knots: tuple[float, ...],
    extra: tuple[float, ...],
) -> dict[int, float]:
    delta: dict[int, list[float]] = {j: [] for j in wins}
    if not wins or e < cutoff:
        return {j: 0.0 for j in wins}
    k, stop = ts.secondary_proton_kernel, ts.proton_al_range
    xs = k.nonelastic_cross_section
    assert xs is not None and k.incident_energy_support is not None
    r0 = stop.range_at_energy(e)
    intervals = inner._depth_quadrature_intervals(
        entrance_energy_mev=e,
        thickness_g_cm2=d,
        depth_steps=24,
        stopping_table=stop,
        incident_energy_knots_mev=knots,
        exit_depth_knots_g_cm2=extra,
    )
    for lower, upper in intervals:
        for z, wz in inner._gauss_legendre_4_samples(lower, upper):
            residual = d - z
            indices = [j for j, (lo, hi) in wins.items() if lo <= residual <= hi]
            if not indices:
                continue
            energy = stop.energy_at_range(r0 - z)
            if energy < cutoff or not k.incident_energy_support.contains(energy):
                continue
            active = inner._active_secondary_products_at_incident_energy(
                kernel=k, incident_energy_mev=energy
            )
            if not active:
                continue
            survival, _ = inner._nonelastic_survival_or_unity(
                output_energy_mev=energy,
                input_energy_mev=e,
                stopping_table=stop,
                cross_section_table=xs,
                integration_steps=64,
                optical_depth_table=optical,
            )
            density = partial(
                inner._integrated_secondary_source_to_exit_per_g_cm2,
                active_products=active,
                nonelastic_cross_section=xs,
                optical_depth_table=optical,
                stopping_table=stop,
                reuse_birth_survival_partition=True,
            )
            for j in indices:
                (m,) = inner._secondary_exit_mappings(
                    output_centers_mev=(OUT[j],),
                    output_edges_mev=edges[j : j + 2],
                    residual_thickness_g_cm2=residual,
                    stopping_table=stop,
                    cross_section_table=xs,
                ).mappings
                if m.attenuation_supported or all(
                    p.emitted_maximum_mev <= m.birth_lower_mev for p in active
                ):
                    continue
                old = density(mapping=m)
                if not old:
                    continue
                # Integrals over birth subintervals are counts, not densities per output bin.
                children = split_mt3_mapping(m, stop, xs)
                if any(
                    not c.attenuation_supported and c.birth_lower_mev < 185.8433 for c in children
                ):
                    raise ValueError("Unexpected positive birth support outside MT3.")
                new = fsum(density(mapping=c) for c in children)
                if new > old * (1 + 2e-13):
                    raise ValueError(
                        "Attenuation unexpectedly increased the local secondary count."
                    )
                delta[j].append(wz * survival * (new - old))
    return {j: fsum(terms) for j, terms in delta.items()}


def check_vector(
    ts: ProtonTransportTables,
    d: float,
    e: float,
    sparse: dict[int, float],
    edges: tuple[float, ...],
    optical: inner._NonelasticOpticalDepthTable,
    knots: tuple[float, ...],
    extra: tuple[float, ...],
) -> Row:
    """Compute full 81-bin legacy and split vectors without any kinematic shortcut."""
    k, stop = ts.secondary_proton_kernel, ts.proton_al_range
    xs = k.nonelastic_cross_section
    assert xs is not None
    op = partial(
        inner._single_incident_secondary_response,
        entrance_energy_mev=e,
        output_centers_mev=OUT,
        output_edges_mev=edges,
        thickness_g_cm2=d,
        depth_steps=24,
        survival_integration_steps=64,
        stopping_table=stop,
        kernel=k,
        optical_depth_table=optical,
        incident_energy_knots=knots,
        exit_depth_knots_g_cm2=extra,
        reuse_birth_survival_partition=True,
    )
    original = inner._secondary_exit_mappings
    old = op()

    def split(**kw: Any) -> inner._SecondaryExitMappingResult:
        m = original(**kw)
        return inner._SecondaryExitMappingResult(
            tuple(c for row in m.mappings for c in split_mt3_mapping(row, stop, xs)),
            m.range_domain_bins,
        )

    with patch.object(inner, "_secondary_exit_mappings", split):
        new = op()
    full = [v - u for u, v in zip(old.counts, new.counts, strict=True)]
    if not any(full) or any(
        not isclose(sparse.get(j, 0.0), change, rel_tol=2e-9, abs_tol=0.0)
        for j, change in enumerate(full)
    ):
        raise ValueError("Sparse result did not reproduce complete independent 81-bin calls.")
    return {
        "shield_g_cm2": d,
        "entrance_mev": e,
        "checked_bin_count": len(full),
        "legacy_sum": fsum(old.counts),
        "delta_from_full_calls": full,
        "delta_from_sparse": {str(j): x for j, x in sparse.items()},
    }


def run() -> Row:
    ts = ProtonTransportTables.load()
    k, stop = ts.secondary_proton_kernel, ts.proton_al_range
    xs = k.nonelastic_cross_section
    assert xs is not None
    birth_max, mt3_max = support(ts)
    rows = catalog()
    edges = log_bin_edges_from_centers(OUT)
    optical = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=xs
    )
    knots = inner._secondary_incident_energy_knots(kernel=k, stopping_table=stop)
    jobs = []
    spot = None
    for d in SHIELDS:
        weights, _ = prepare(rows, d, stop, mt3_max)
        wins = affected_bins(edges, d, stop, birth_max, mt3_max)
        cutoff = earliest_incident(k, min(edges[j] for j in wins)) if wins else float("inf")
        depth = (
            inner._prepare_exit_depth_partition(
                output_edges_mev=edges,
                thickness_g_cm2=d,
                stopping_table=stop,
                kernel=k,
                options=inner.DepthCrossingQuadrature(),
            )
            if d
            else None
        )
        extra = depth.knots_g_cm2 if depth else ()
        calc = partial(
            response,
            ts,
            d,
            edges=edges,
            wins=wins,
            cutoff=cutoff,
            optical=optical,
            knots=knots,
            extra=extra,
        )
        es = sorted(weights)
        acc: list[dict[int, list[float]]] = [{j: [] for j in wins} for _ in rows]
        for e in es:
            change = calc(e)
            for idx, w in weights[e]:
                for j, v in change.items():
                    if v:
                        acc[idx][j].append(w * v)
        out = []
        for row, terms in zip(rows, acc, strict=True):
            delta = [fsum(terms[j]) if j in terms else 0.0 for j in range(len(OUT))]
            out.append(
                {
                    **{key: row[key] for key in ("orbit", "source", "mode", "level", "xy_sha256")},
                    "shield_g_cm2": d,
                    "unit": "cm^-2 s^-1" if row["mode"] == "peak" else "cm^-2",
                    "delta_counts": delta,
                    "delta_integral": fsum(delta),
                }
            )
        if d == 10:
            spot = check_vector(ts, d, 199.0, calc(199.0), edges, optical, knots, extra)
        jobs.append(
            {
                "shield_g_cm2": d,
                "centres_sha256": digest(es),
                "distinct_input_centres": len(es),
                "entrance_centres_needing_depth": sum(e >= cutoff for e in es),
                "residual_windows_g_cm2": {str(j): v for j, v in wins.items()},
                "depth_crossings": len(extra),
                "rows": out,
            }
        )
    return {
        "schema": "radar.stage4.secondary.mt3.batch_delta.v1",
        "normative_export_allowed": False,
        "status": "INCOMPLETE",
        "input_measure": "native centre times full input cell width",
        "difference": "split MT3 secondary survival minus original whole-bin MT3 policy; counts per exit bin",
        "uncovered_primary_attenuation_changed": False,
        "added_reaction_coverage": False,
        "time_multiplier": "none",
        "first_generation_only": True,
        "no_cm_to_lab": True,
        "maximum_birth_histogram_edge_mev": birth_max,
        "mt3_upper_mev": mt3_max,
        "output_edges_mev": edges,
        "full_vector_spot": spot,
        "jobs": jobs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose an unused path.")
    write_new_json_report(args.output, run())
