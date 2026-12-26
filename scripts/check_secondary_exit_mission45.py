"""Step 4.5: nested 81 to 162 exit bins, GCR, 1 g/cm², entrance GL4, depth 24."""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
from math import fsum, isclose, isfinite
from pathlib import Path
from time import perf_counter

from radar.validation import source_grid_matrix as matrix
from radar.validation.report_io import write_new_json_report
from scripts import check_secondary_depth_mission45 as depth
from scripts import check_secondary_gl4_mission45 as gl4
from scripts import stage4_secondary_batch_operator as batch
from scripts.stage4_secondary_batch_operator import Row
from scripts.stage4_secondary_panel_batch import panel_weights


def _scripts() -> dict[str, str]:
    path = Path(__file__)
    return {**depth._scripts(), path.name: sha256(path.read_bytes()).hexdigest()}


def _aggregate(row: Row) -> Row:
    """Conserve mass, never average two densities on unequal sub-bins."""
    _, fine = batch.exit_grid(True)
    _, edges = batch.exit_grid(False)
    values = row["counts"]
    if (
        row["edges_mev"] != fine
        or fine[::2] != edges
        or len(values) != len(fine) - 1
        or not all(isfinite(x) and x >= 0 for x in values)
        or fsum(values) != row["integral"]
    ):
        raise ValueError("Invalid nested exit grid, counts or total.")
    if any(
        n / (b - a) != y
        for n, a, b, y in zip(values, fine[:-1], fine[1:], row["density_per_mev"], strict=True)
    ):
        raise ValueError("Inconsistent fine exit density.")
    counts = [fsum(pair) for pair in zip(values[::2], values[1::2], strict=True)]
    if not isclose(fsum(counts), row["integral"], rel_tol=1e-15):
        raise ValueError("Rebinning changed the secondary count.")
    return dict(
        row,
        edges_mev=edges,
        counts=counts,
        integral=fsum(counts),
        density_per_mev=[
            v / (b - a) for v, a, b in zip(counts, edges[:-1], edges[1:], strict=True)
        ],
    )


def _shape(old: Row, new: Row) -> Row:
    """L1 distance of the two published step functions, not a second transport."""
    edges = new["edges_mev"]
    if old["edges_mev"] != edges[::2]:
        raise ValueError("Physical windows must coincide.")
    differences = []
    details = []
    total = new["integral"]
    for j, (a, b, y, n) in enumerate(
        zip(edges[:-1], edges[1:], new["density_per_mev"], new["counts"], strict=True)
    ):
        x = old["density_per_mev"][j // 2]
        delta = (x - y) * (b - a)
        differences.append(abs(delta))
        if x != y and (not y or abs(x - y) / y >= 0.01):
            details.append(
                dict(
                    bin_mev=(a, b),
                    coarse_density=x,
                    fine_density=y,
                    fine_count=n,
                    absolute_count_change=abs(delta),
                    percent=100 * abs(x - y) / y if y else None,
                    signed_percent_of_integral=100 * delta / total if total else None,
                )
            )
    return dict(
        histogram_l1_percent=100 * fsum(differences) / total if total else None,
        histogram_differences_ge_one_percent=details,
    )


def _comparisons(coarse: list[Row], job: Row) -> list[Row]:
    rebinned = dict(job, rows=[_aggregate(r) for r in job["rows"]])
    results = depth._compare(coarse, rebinned, axis="exit_bins")
    by_key = {depth._key(r): r for r in coarse}
    for result, fine in zip(results, job["rows"], strict=True):
        result.update(_shape(by_key[depth._key(result)], fine))
    return results


def build_report(path: Path, digest: str, baseline: Path, base_sha: str, workers: int) -> Row:
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Expected 1 to 6 workers.")
    pins, scripts = matrix._pins(), _scripts()
    controls, coarse, rows = depth._inputs(path, digest, baseline, base_sha, pins)
    centers, edges = batch.exit_grid(True)
    start = perf_counter()
    job = batch.job(
        rows,
        1.0,
        preflight=False,
        builder=panel_weights,
        depth_steps=24,
        split_exit=True,
        sampler=batch._serial if workers == 1 else partial(gl4._sample, workers=workers),
    )
    elapsed = perf_counter() - start
    if pins != matrix._pins() or scripts != _scripts():
        raise ValueError("Transport inputs or code changed during execution.")
    return dict(
        controls,
        schema="radar.stage4.secondary_exit_mission.v1",
        scripts_sha256=scripts,
        baseline_sha256=base_sha,
        workers=workers,
        transport_seconds=elapsed,
        depth_steps=24,
        max_depth_knots=128,
        subdivisions=1,
        baseline_exit_bins=controls["exit_bins"],
        exit_bins=len(centers),
        output_centers_mev=centers,
        exit_edges_sha256=batch.digest(edges),
        scope="GCR secondary protons, one generation. Geometric bisection of exact exit edges. "
        "Compare sums of child counts on parent bins. Separately compare step densities "
        "on the fine partition. No extrapolation or model qualification.",
        job=job,
        comparisons=_comparisons(coarse, job),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matrix", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--baseline-sha256", default=depth.BASELINE)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new report path.")
    result = build_report(
        args.matrix, args.sha256, args.baseline, args.baseline_sha256, args.workers
    )
    write_new_json_report(args.output, result)
    for item in result["comparisons"]:
        print(
            item["orbit"],
            item["mode"],
            item["level"],
            item["status"],
            item["integral_percent"],
            len(item["failed_bins"]),
            item["histogram_l1_percent"],
        )
