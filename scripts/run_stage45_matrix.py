"""Run one stage-4.5 roster and preserve independent refinements as checkpoints."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from hashlib import sha256
from math import fsum, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from radar.core.constants import DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV as SEP
from radar.shielding import proton_al_secondary as inner
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from radar.validation import source_grid_matrix as matrix
from radar.validation.report_io import write_new_json_report
from scripts.stage4_secondary_batch_operator import SHIELDS, Row, digest, exit_grid
from scripts.stage45_native import LIB, Responses
from scripts.stage45_sources import load_rows
from scripts.stage45_weights import weights

# Only one axis at a time changes with respect to base.
RUNS = {"base": (1, 1, 1), "incident": (2, 1, 1), "depth": (1, 2, 1), "exit": (1, 1, 2)}


def pins() -> Row:
    root = Path(__file__).parent
    files = [
        root / name
        for name in (
            "stage45_response.c",
            "stage45_native.py",
            "stage45_sources.py",
            "stage45_erb_inputs.py",
            "stage45_weights.py",
            "stage4_secondary_panel_batch.py",
            "stage4_secondary_batch_operator.py",
            "check_secondary_mission45.py",
            "stage4_secondary_batch_inputs.py",
            "run_stage45_matrix.py",
        )
    ]
    return {
        **{p.name: sha256(p.read_bytes()).hexdigest() for p in (*files, LIB)},
        "runtime": digest(matrix._pins()),
    }


def grids(rows: list[Row]) -> dict[str, tuple[float, ...]]:
    result = {"gcr": exit_grid(False)[1], "sep": log_bin_edges_from_centers(SEP)}
    for r in rows:
        src = r["source"]
        if src in ("ap8", "ap9"):
            edges = r["edges_mev"] or log_bin_edges_from_centers(r["x"])
            if result.setdefault(src, edges) != edges:
                raise ValueError("Inconsistent ERB grid.")
    if {s: len(e) - 1 for s, e in result.items()} != {"gcr": 81, "sep": 83, "ap8": 35, "ap9": 107}:
        raise ValueError("Unexpected output windows.")
    return result


def layout(domains: dict[str, tuple[float, ...]], split: int) -> tuple[float, ...]:
    common = tuple(sorted({e for x in domains.values() for e in x} | {150.0}))
    if split == 1:
        return common
    if split != 2:
        raise ValueError("Expected nested bisection.")
    fine = tuple(y for a, b in zip(common, common[1:]) for y in (a, sqrt(a * b))) + (common[-1],)
    if any(b <= a for a, b in zip(fine, fine[1:])):
        raise ValueError("Collapsed channel.")
    return fine


def run(rows: list[Row], d: float, run_name: str, engine: Responses, workers: int) -> Row:
    start = perf_counter()
    sub, halves, split = RUNS[run_name]
    domains = grids(rows)
    edges = layout(domains, split)
    k = load_normative_secondary_proton_kernel()
    s = load_normative_proton_al_range_table()
    if d:
        depth = inner._prepare_exit_depth_partition(
            output_edges_mev=edges,
            thickness_g_cm2=d,
            stopping_table=s,
            kernel=k,
            options=inner.DepthCrossingQuadrature(),
        )
        if not depth.budget_exceeded or depth.knots_g_cm2:
            raise ValueError("Unmatched depth controls.")
    upper = max(g[-1] for p in k.products for g in p.emitted_energy_mev_by_incident)
    end = bisect_right(edges, upper)
    if (
        end >= len(edges)
        or edges[0] < s.energy_mev[0]
        or s.range_at_energy(edges[-1]) + d > s.max_range_g_cm2
    ):
        raise ValueError("Invalid complete window.")
    w, ledger = weights(rows, d, sub)
    es = sorted(w)
    vals = engine.compute(es, d, edges[: end + 1], halves, workers)
    # Omitted upper bins have no birth support, not missing nuclear physics.
    coeff = np.zeros((len(rows), len(es)))
    for j, e in enumerate(es):
        for i, v in w[e]:
            coeff[i, j] = v
    result = []
    for i, (r, book) in enumerate(zip(rows, ledger, strict=True)):
        lo, hi = domains[r["source"]][0], domains[r["source"]][-1]
        low, high = edges.index(lo), edges.index(hi)
        counts = [fsum(column) for column in (vals[:, :-1] * coeff[i, :, None]).T] + [0.0] * (
            len(edges) - 1 - end
        )
        if not low < edges.index(150.0) < high or (not d and any(counts)):
            raise ValueError("Invalid interval or generation in vacuum.")
        result.append(
            dict(
                **{
                    key: r[key]
                    for key in (
                        "orbit",
                        "source",
                        "mode",
                        "level",
                        "xy_sha256",
                        "incident_unit",
                        "ordinate_basis",
                        "version",
                        "provenance",
                    )
                },
                **book,
                counts=counts,
                integral=fsum(counts[low:high]),
                below_window=fsum(counts[:low]),
                above_window=fsum(counts[high:]),
                threshold150=fsum(counts[edges.index(150.0) : high]),
                missing_attenuation_on_shared_grid=bool(np.any((coeff[i] > 0) & (vals[:, -1] > 0))),
                unit="cm^-2 s^-1" if r["mode"] == "peak" else "cm^-2",
            )
        )
    return dict(
        name=run_name,
        shield_g_cm2=d,
        edges_mev=edges,
        domains=domains,
        rows=result,
        subdivisions=sub,
        depth_steps=24,
        depth_bisections=halves - 1,
        depth_budget_exceeded=bool(d),
        depth_crossings=0,
        exit_subdivisions=split,
        maximum_pdf_energy_mev=upper,
        energies_sha256=digest(es),
        physical_response_calls=len(es),
        elapsed_s=perf_counter() - start,
    )


def launch(folder: Path, workers: int) -> None:
    folder.mkdir(exist_ok=False)
    initial = pins()
    rows = load_rows()
    engine = Responses()
    failures = []
    for d in SHIELDS:
        for name in RUNS:
            if not d and name != "base":
                continue
            label = f"{d:g}_{name}"
            print("start", label, flush=True)
            try:
                job = run(rows, d, name, engine, workers)
            except ValueError as exc:
                print("FAILED", label, exc, flush=True)
                failures.append(label)
                continue
            if initial != pins():
                raise RuntimeError("Inputs or validation code changed.")
            report = dict(
                schema="radar.stage45.all_sources.v1",
                pins=initial,
                source_digest=digest(rows),
                workers=workers,
                job=job,
                status="INCOMPLETE",
                normative_export_allowed=False,
                physical_accuracy_verified=False,
                time_factor="none",
                reaction_maximum_mev=200.0,
                scope="First generation; common exit refinement; MT3 complete mapped bin or unity.",
            )
            write_new_json_report(folder / (label + ".json"), report)
            print(
                "done",
                label,
                job["physical_response_calls"],
                round(job["elapsed_s"], 2),
                flush=True,
            )
    if failures:
        raise RuntimeError(f"Incomplete matrix: {failures}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = cli.parse_args()
    launch(args.folder, args.workers)
