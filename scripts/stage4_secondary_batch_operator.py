"""Batch the ordinary centre-times-width OST secondary-proton operator on one fixed exit grid.

Only the per-incident-particle response is shared. Each source retains its
original sampling, amplitudes, units and its own complete input-cell boundaries.
This is the historical whole-output-bin MT3 policy, not the split-MT3 experiment.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.shielding import proton_al_secondary as inner
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, log_bin_edges_from_centers
from radar.shielding.proton_incident_panels import _outside_reaction_support_at_every_depth
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from radar.validation.report_io import write_new_json_report

SHIELDS = (0.0, 0.01, 0.1, 1.0, 3.0, 10.0)
Row = dict[str, Any]


def digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def validate_curve(row: Row) -> None:
    xs, ys = row["x"], row["y"]
    if (
        len(xs) < 2
        or len(xs) != len(ys)
        or not all(isfinite(x) and x > 0 for x in xs)
        or not all(b > a for a, b in zip(xs, xs[1:]))
        or not all(isfinite(y) and y >= 0 for y in ys)
    ):
        raise ValueError("Invalid native differential point spectrum.")


def catalog() -> list[Row]:
    if TYPE_CHECKING or __package__:
        from . import stage4_secondary_batch_inputs as archive
    else:
        import stage4_secondary_batch_inputs as archive

    levels = archive.levels()
    rows = []
    for level in (2, 4):
        for (orbit, source, mode), s in sorted(levels[level].items()):
            rows.append(
                {
                    "orbit": orbit,
                    "source": source,
                    "mode": mode,
                    "level": level,
                    "x": s.x,
                    "y": s.y,
                    "xy_sha256": digest((s.x, s.y)),
                    "incident_unit": s.y_unit.value,
                    "time_factor": "none",
                    "version": s.model_reference.version if s.model_reference else None,
                }
            )
    expected = {
        (o, s, m, j)
        for o in ("LEO", "GEO", "HEO")
        for s in ("gcr", "sep", "erb")
        for m in ("peak", "cumulative")
        for j in (2, 4)
    }
    if (
        len(rows) != len(expected)
        or {(r["orbit"], r["source"], r["mode"], r["level"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete orbital proton roster.")
    return rows


def prepare(
    rows: list[Row], d: float, stop: ProtonAlRangeEnergyTable, maximum: float
) -> tuple[dict[float, list[tuple[int, float]]], list[Row]]:
    weights: dict[float, list[tuple[int, float]]] = {}
    ledger = []
    for idx, row in enumerate(rows):
        validate_curve(row)
        xs, ys = row["x"], row["y"]
        edges = log_bin_edges_from_centers(xs)
        used, omitted, outside, partial = [], [], [], []
        for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
            w = (edges[i + 1] - edges[i]) * y
            if not isfinite(w) or w < 0:
                raise ValueError("Nonfinite or negative native incident-cell count.")
            if w == 0:
                continue
            if edges[i] < stop.energy_mev[0] or edges[i + 1] > stop.energy_mev[-1]:
                outside.append(w)
            elif d > 0 and _outside_reaction_support_at_every_depth(x, d, stop, maximum):
                # The represented kernel omits these energies, not a physical zero.
                omitted.append(w)
            else:
                used.append(w)
                if x > maximum:
                    partial.append(w)
                if d > 0:
                    weights.setdefault(x, []).append((idx, w))
        total = fsum((fsum(used), fsum(omitted), fsum(outside)))
        if not isclose(
            total,
            fsum(y * (b - a) for y, a, b in zip(ys, edges, edges[1:], strict=False)),
            rel_tol=3e-15,
            abs_tol=0.0,
        ):
            raise ValueError("Original centre-times-width measure not conserved.")
        ledger.append(
            {
                "incident_mass_centres": total,
                "outside_complete_range_cell": fsum(outside),
                "entire_centre_path_outside_reaction_support": fsum(omitted),
                "in_response_domain": fsum(used),
                "of_which_entrance_above_reaction_max": fsum(partial),
            }
        )
    return weights, ledger


def compare(a: Row, b: Row) -> Row:
    if a["edges_mev"] != b["edges_mev"] or a["unit"] != b["unit"]:
        raise ValueError("Compare only like units and identical complete output intervals.")
    x, y = a["counts"], b["counts"]
    if len(x) != len(y) or len(x) + 1 != len(a["edges_mev"]):
        raise ValueError("Missing or duplicated output bins.")
    total = fsum(y)
    if not all(isfinite(n) and n >= 0 for n in (*x, *y)):
        raise ValueError("Invalid secondary output.")
    return {
        "integral_difference_over_fine": (fsum(x) - total) / total if total else None,
        "bin_count_l1_over_fine": fsum(abs(i - j) for i, j in zip(x, y, strict=True)) / total
        if total
        else None,
        "fine_positive_coarse_zero": sum(i == 0 and j > 0 for i, j in zip(x, y, strict=True)),
        "coarse_positive_fine_zero": sum(j == 0 and i > 0 for i, j in zip(x, y, strict=True)),
        "both_zero_integrals": fsum(x) == total == 0,
    }


Weights = dict[float, list[tuple[int, float]]]
Builder = Callable[
    [list[Row], float, ProtonAlRangeEnergyTable, inner.SecondaryProtonKernel],
    tuple[Weights, list[Row]],
]


Response = Callable[..., inner._SingleIncidentResponse]
Sample = tuple[float, tuple[float, ...], bool]
Sampler = Callable[[Response, list[float]], Iterable[Sample]]


def _serial(response: Response, energies: list[float]) -> Iterable[Sample]:
    for e in energies:
        r = response(entrance_energy_mev=e)
        yield e, r.counts, r.attenuation_missing


def exit_grid(split_exit: bool) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Keep the original edges exactly, including both ends of the window."""
    if type(split_exit) is not bool:
        raise ValueError("split_exit must be a bool.")
    edges = log_bin_edges_from_centers(OUT)
    if not split_exit:
        return OUT, edges
    fine = tuple(x for a, b in zip(edges, edges[1:]) for x in (a, sqrt(a * b))) + (edges[-1],)
    if any(a >= b for a, b in zip(fine, fine[1:])):
        raise ValueError("Cannot bisect a degenerate output bin.")
    return tuple(sqrt(a * b) for a, b in zip(fine, fine[1:])), fine


def job(
    rows: list[Row], d: float, *, preflight: bool, builder: Builder | None = None,
    sampler: Sampler = _serial, depth_steps: int = 24,
    split_exit: bool = False,
) -> Row:
    centers, edges = exit_grid(split_exit)
    if type(depth_steps) is not int or depth_steps not in (24, 48):
        raise ValueError("Expected 24 or 48 base depth intervals.")
    if not rows or any(row["mode"] not in ("peak", "cumulative") for row in rows):
        raise ValueError("A nonempty source roster with explicit timing modes is required.")
    if not isfinite(d) or d < 0:
        raise ValueError("Negative or nonfinite Al thickness.")
    stop, k = load_normative_proton_al_range_table(), load_normative_secondary_proton_kernel()
    xs = k.nonelastic_cross_section
    if xs is None or k.incident_energy_support is None or len(k.products) != 10:
        raise ValueError("Expected complete retained reaction/attenuation tables.")
    weights, ledger = (
        prepare(rows, d, stop, k.incident_energy_support.maximum_mev)
        if builder is None
        else builder(rows, d, stop, k)
    )
    es = sorted(weights)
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
    response = partial(
        inner._single_incident_secondary_response,
        output_centers_mev=centers,
        output_edges_mev=edges,
        thickness_g_cm2=d,
        depth_steps=depth_steps,
        survival_integration_steps=64,
        stopping_table=stop,
        kernel=k,
        incident_energy_knots=inner._secondary_incident_energy_knots(kernel=k, stopping_table=stop),
        exit_depth_knots_g_cm2=depth.knots_g_cm2 if depth else (),
        optical_depth_table=inner._build_nonelastic_optical_depth_table(
            stopping_table=stop, cross_section_table=xs
        ),
        reuse_birth_survival_partition=True,
    )
    base = {
        "shield_g_cm2": d,
        "planned_distinct_responses": len(es),
        "energies_sha256": digest(es),
        "depth_budget_exceeded": bool(depth and depth.budget_exceeded),
        "depth_crossings": len(depth.knots_g_cm2) if depth else 0,
    }
    if preflight:
        samples = []
        for j in range(min(6, len(es))):
            e = es[(2 * j + 1) * len(es) // (2 * min(6, len(es)))]
            tic = perf_counter()
            r = response(entrance_energy_mev=e)
            samples.append({"energy": e, "elapsed_s": perf_counter() - tic, "sum": fsum(r.counts)})
        return {
            **base,
            "samples": samples,
            "estimated_serial_s_not_bound": fsum(s["elapsed_s"] for s in samples)
            * len(es)
            / len(samples)
            if samples
            else 0.0,
        }
    contrib: list[list[list[float]]] = [[[] for _ in centers] for _ in rows]
    attenuation = [False] * len(rows)
    for e, (sample_e, values, missing) in zip(es, sampler(response, es), strict=True):
        if sample_e != e:
            raise ValueError("Unexpected incident response energy or order.")
        if len(values) != len(centers) or any(v < 0 or not isfinite(v) for v in values):
            raise ValueError("Invalid per-incident response.")
        for index, w in weights[e]:
            attenuation[index] |= missing
            for col, count in zip(contrib[index], values, strict=True):
                if count:
                    col.append(w * count)
    result = []
    for row, book, terms, absent in zip(rows, ledger, contrib, attenuation, strict=True):
        counts = [fsum(t) for t in terms]
        result.append(
            {
                **{k: v for k, v in row.items() if k not in ("x", "y")},
                **book,
                "shield_g_cm2": d,
                "attenuation_missing_for_represented_output": absent,
                "status": "INCOMPLETE" if d else "zero_shield_secondary_identity",
                "unit": "cm^-2 s^-1" if row["mode"] == "peak" else "cm^-2",
                "edges_mev": edges,
                "counts": counts,
                "integral": fsum(counts),
                "density_per_mev": [
                    c / (b - a) for c, a, b in zip(counts, edges, edges[1:], strict=False)
                ],
            }
        )
    return {**base, "physical_response_calls": len(es), "rows": result}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = catalog()
    task = partial(job, rows, preflight=args.preflight)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(task, SHIELDS))
    else:
        results = list(map(task, SHIELDS))
    out: Row = {
        "schema": "radar.stage4.secondary_centre_batch.v1",
        "source_grid_levels": [2, 4],
        "status": "INCOMPLETE",
        "physical_accuracy_verified": False,
        "normative_export_allowed": False,
        "mt3_policy": "legacy_complete_mapped_output_bin_or_unity",
        "depth_steps": 24,
        "survival_steps": 64,
        "outer": "each original input centre times its derived log cell width",
        "output_centres_mev": OUT,
        "output_grid": "fixed 81-centre grid, separate from orbital input",
        "zero_shield_policy": "identically zero secondary component projected on the fixed output bins",
        "assumptions": [
            "represented first generation, Al27 retained MF3/MF6, no CM-to-LAB",
            "straight radial CSDA, finite data domain, no absent physical contribution estimated",
            "unchanged shared depth budget/fallback; bin shape and depth convergence not presumed",
        ],
        "preflight": args.preflight,
        "jobs": results,
    }
    if not args.preflight:
        comps = []
        for group in results:
            keyed = {(r["orbit"], r["source"], r["mode"], r["level"]): r for r in group["rows"]}
            for (orbit, src, mode, j), b in keyed.items():
                if j != 4:
                    continue
                a = keyed[orbit, src, mode, 2]
                comps.append(
                    {
                        "orbit": orbit,
                        "source": src,
                        "mode": mode,
                        "shield_g_cm2": group["shield_g_cm2"],
                        "independent_source_grid_refinement": src != "erb",
                        **compare(a, b),
                    }
                )
        if len(comps) != 108:
            raise ValueError("Partial matrix.")
        out["comparisons"] = comps
    write_new_json_report(args.output, out)


if __name__ == "__main__":
    main()
