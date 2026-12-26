"""GL4 on a common refinement of the ORIGINAL finite orbital proton point spectra.

Exactly the same historic inner depth/MT3/output operator as the centre batch.
No signal or endpoint is extrapolated outside any individual input domain.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import fsum, isclose
from pathlib import Path
from typing import TYPE_CHECKING

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.shielding import proton_al_secondary as inner
from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.proton_incident_panels import (
    _outside_reaction_support_at_every_depth,
    _refined_intervals,
)
from radar.validation.report_io import write_new_json_report

if TYPE_CHECKING or __package__:
    from .stage4_secondary_batch_operator import (
        SHIELDS, Row, Weights, catalog, compare, job, validate_curve,
    )
else:
    from stage4_secondary_batch_operator import (
        SHIELDS, Row, Weights, catalog, compare, job, validate_curve,
    )


def ends(row: Row, a: float, b: float) -> tuple[float, float] | None:
    xs, ys = row["x"], row["y"]
    if b <= xs[0] or a >= xs[-1]:
        return None
    if not xs[0] <= a < b <= xs[-1]:
        raise ValueError("A common panel straddles the support of an original source.")

    def value(x: float) -> float:
        j = min(len(xs) - 2, bisect_right(xs, x) - 1)
        t = (x - xs[j]) / (xs[j + 1] - xs[j])
        return float((1 - t) * ys[j] + t * ys[j + 1])

    return value(a), value(b)


def panel_weights(
    rows: list[Row], d: float, stop: ProtonAlRangeEnergyTable, kernel: inner.SecondaryProtonKernel,
    *, subdivisions: int = 1,
) -> tuple[Weights, list[Row]]:
    if type(subdivisions) is not int or subdivisions not in (1, 2):
        raise ValueError("Compare the original GL4 partition with one bisection only.")
    for row in rows:
        validate_curve(row)
    support = kernel.incident_energy_support
    assert support is not None
    orig = tuple(sorted({e for r in rows for e in r["x"]}))
    knots = inner._active_cell_incident_energy_knots(kernel=kernel, stopping_table=stop)
    if knots != inner._secondary_incident_energy_knots(kernel=kernel, stopping_table=stop):
        raise ValueError("The fixed incident and inner depth knots differ from centre baseline.")
    boundaries = inner._point_source_quadrature_boundaries(
        source_nodes=orig, incident_energy_knots=knots, stopping_table=stop, thickness_g_cm2=d
    )
    raw: dict[tuple[float, int], list[float]] = defaultdict(list)
    areas: list[dict[str, list[float]]] = [defaultdict(list) for _ in rows]
    limited = [0] * len(rows)
    intervals, unsplittable = _refined_intervals(boundaries, subdivisions)
    for a, b in intervals:
        # Freeze the support decision on the parent. A conservative range
        # proof on just one child must not change the integration domain.
        parent = boundaries[bisect_right(boundaries, a) - 1]
        coord = tuple(
            (a + (0.5 * (1 + n)) * (b - a), 0.5 * (1 + n), 0.5 * w * (b - a))
            for n, w in zip(
                inner._GAUSS_LEGENDRE_4_NODES, inner._GAUSS_LEGENDRE_4_WEIGHTS, strict=True
            )
        )
        category = (
            "outside_stopping_domain"
            if a < stop.energy_mev[0] or b > stop.energy_mev[-1]
            else "all_depths_outside_reaction_support"
            if d > 0 and _outside_reaction_support_at_every_depth(parent, d, stop, support.maximum_mev)
            else "represented"
        )
        for i, row in enumerate(rows):
            ep = ends(row, a, b)
            if ep is None:
                continue
            ya, yb = ep
            area = (b - a) * (0.5 * ya + 0.5 * yb)
            areas[i][category].append(area)
            if area == 0 or category != "represented" or d == 0:
                continue
            if a >= support.maximum_mev:
                areas[i]["above_maximum"].append(area)
            if a < support.maximum_mev < b:
                raise ValueError("Reaction upper boundary missing from common GL4 partition.")
            if len({c[0] for c in coord}) < 4 or any(not a < c[0] < b for c in coord):
                limited[i] += 1
                areas[i]["limited"].append(area)
            for e, frac, w in coord:
                if not a <= e <= b:
                    raise ValueError("Rounded response coordinate escaped panel.")
                original_weight = w * ((1 - frac) * ya + frac * yb)
                if original_weight:
                    raw[e, i].append(original_weight)
    weights: Weights = {}
    source_weights: list[list[float]] = [[] for _ in rows]
    for (e, i), terms in raw.items():
        weight = fsum(terms)
        weights.setdefault(e, []).append((i, weight))
        source_weights[i].append(weight)
    ledger = []
    for i, (r, parts) in enumerate(zip(rows, areas, strict=True)):
        native = fsum(
            (b - a) * (0.5 * c + 0.5 * f)
            for a, b, c, f in zip(r["x"], r["x"][1:], r["y"], r["y"][1:], strict=False)
        )
        measured = {
            k: fsum(parts[k])
            for k in (
                "represented",
                "outside_stopping_domain",
                "all_depths_outside_reaction_support",
            )
        }
        if not isclose(native, fsum(measured.values()), rel_tol=4e-14):
            raise ValueError(
                "Common partition does not preserve original finite-domain source integral."
            )
        if d and not isclose(fsum(source_weights[i]), measured["represented"], rel_tol=4e-14):
            raise ValueError("Weights do not conserve original represented source integral.")
        ledger.append(
            {
                "incident_point_integral": native,
                "in_response_domain": measured["represented"],
                "entire_panel_path_outside_reaction_support": measured[
                    "all_depths_outside_reaction_support"
                ],
                "outside_panel_range_domain": measured["outside_stopping_domain"],
                "of_which_entrance_above_reaction_max": fsum(parts["above_maximum"]),
                "response_resolution_limited_panels": limited[i],
                "resolution_limited_incident_integral": fsum(parts["limited"]),
                "subdivisions": subdivisions,
                "unsplittable_intervals": unsplittable,
                "integration_intervals": len(intervals),
                "common_intervals": len(boundaries) - 1,
                "common_boundaries_exactly_distinct": len(boundaries),
                "native_support_mev": (r["x"][0], r["x"][-1]),
            }
        )
    return weights, ledger


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    task = partial(job, catalog(), preflight=args.preflight, builder=panel_weights)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(task, SHIELDS))
    out: Row = {
        "schema": "radar.stage4.secondary_common_gl4_batch.v1",
        "source_grid_levels": [2, 4],
        "preflight": args.preflight,
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "physical_accuracy_verified": False,
        "outer_gl4_convergence_verified": False,
        "outer": "GL4/one panel on union of original nodes, direct and full-depth mapped incident knots",
        "mt3_policy": "legacy_complete_mapped_output_bin_or_unity",
        "depth_steps": 24,
        "survival_steps": 64,
        "output_centres_mev": OUT,
        "time_factor": "none",
        "source_extrapolation": False,
        "assumptions": [
            "represented first generation, Al27 retained MF3/MF6; no CM-to-LAB",
            "straight radial CSDA, finite model data domain, no missing physics estimated",
            "same shared depth budget/fallback as the centre batch; fixed exit grid",
        ],
        "jobs": results,
    }
    if not args.preflight:
        comps = []
        for g in results:
            keyed = {(r["orbit"], r["source"], r["mode"], r["level"]): r for r in g["rows"]}
            for (o, s, m, j), b in keyed.items():
                if j == 4:
                    comps.append(
                        {
                            "orbit": o,
                            "source": s,
                            "mode": m,
                            "shield_g_cm2": g["shield_g_cm2"],
                            "independent_source_grid_refinement": s != "erb",
                            **compare(keyed[o, s, m, 2], b),
                        }
                    )
        if len(comps) != 108:
            raise ValueError("Incomplete panel batch.")
        out["comparisons"] = comps
    write_new_json_report(args.output, out)


if __name__ == "__main__":
    main()
