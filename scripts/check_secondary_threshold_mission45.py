"""Step 4.5: insert 150 MeV in the exit partition, then bisect its actual bins."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from functools import partial
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from time import perf_counter

from radar.shielding import proton_al_secondary as inner
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from radar.validation import source_grid_matrix as matrix
from radar.validation.report_io import write_new_json_report
from scripts import check_secondary_depth_mission45 as depth
from scripts import check_secondary_exit_mission45 as exit_check
from scripts import check_secondary_gl4_mission45 as gl4
from scripts import stage4_secondary_batch_operator as batch
from scripts.stage4_secondary_batch_operator import Row
from scripts.stage4_secondary_panel_batch import panel_weights

THRESHOLD = 150.0
FINE_SHA = "936877683b133699aa1219001f0fab0bea8df7c0c9802012f5b3f4d6decf6e28"


def _fold(rows: list[Row], edges: tuple[float, ...], workers: int) -> Row:
    """Direct bin integrals, retaining the full grid's depth policy even on a short strip."""
    if (
        len(edges) < 2
        or not all(isfinite(x) and x > 0 for x in edges)
        or any(a >= b for a, b in zip(edges, edges[1:]))
    ):
        raise ValueError("Invalid exit edges.")
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Expected 1 to 6 workers.")
    if not rows or any(r["mode"] not in ("peak", "cumulative") for r in rows):
        raise ValueError("Expected explicit timing modes.")
    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    xs = kernel.nonelastic_cross_section
    if (
        xs is None
        or len(kernel.products) != 10
        or edges[0] < stop.energy_mev[0]
        or edges[-1] > stop.energy_mev[-1]
        or stop.range_at_energy(edges[-1]) + 1.0 > stop.max_range_g_cm2
    ):
        raise ValueError("Incomplete coverage of the requested exit strip.")
    centers = tuple(sqrt(a * b) for a, b in zip(edges, edges[1:]))
    weights, ledger = panel_weights(rows, 1.0, stop, kernel, subdivisions=1)
    energies = sorted(weights)
    response = partial(
        inner._single_incident_secondary_response,
        output_centers_mev=centers,
        output_edges_mev=edges,
        thickness_g_cm2=1.0,
        depth_steps=24,
        survival_integration_steps=64,
        stopping_table=stop,
        kernel=kernel,
        incident_energy_knots=inner._secondary_incident_energy_knots(
            kernel=kernel, stopping_table=stop
        ),
        exit_depth_knots_g_cm2=(),
        optical_depth_table=inner._build_nonelastic_optical_depth_table(
            stopping_table=stop, cross_section_table=xs
        ),
        reuse_birth_survival_partition=True,
    )
    samples = (
        batch._serial(response, energies)
        if workers == 1
        else gl4._sample(response, energies, workers=workers)
    )
    terms: list[list[list[float]]] = [[[] for _ in centers] for _ in rows]
    missing = [False] * len(rows)
    for e, (actual, values, absent) in zip(energies, samples, strict=True):
        if (
            actual != e
            or len(values) != len(centers)
            or not all(isfinite(v) and v >= 0 for v in values)
        ):
            raise ValueError("Missing or invalid monoenergetic response.")
        for i, weight in weights[e]:
            missing[i] |= absent
            for col, value in zip(terms[i], values, strict=True):
                if value:
                    col.append(weight * value)
    results = []
    for r, book, columns, flag in zip(rows, ledger, terms, missing, strict=True):
        counts = [fsum(col) for col in columns]
        results.append(
            dict(
                {k: v for k, v in r.items() if k not in ("x", "y")},
                **book,
                edges_mev=edges,
                counts=counts,
                integral=fsum(counts),
                attenuation_missing_for_represented_output=flag,
                unit="cm^-2 s^-1" if r["mode"] == "peak" else "cm^-2",
                status="INCOMPLETE",
            )
        )
    return dict(
        physical_response_calls=len(energies), energies_sha256=batch.digest(energies), rows=results
    )


def _layouts() -> tuple[tuple[float, ...], tuple[float, ...], float]:
    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    original = batch.exit_grid(False)[1]
    emitted_max = max(g[-1] for p in kernel.products for g in p.emitted_energy_mev_by_incident)
    start = bisect_right(original, THRESHOLD) - 1
    end = bisect_right(original, emitted_max)
    if not (original[start] < THRESHOLD < original[start + 1] < emitted_max < original[end]):
        raise ValueError("Unexpected threshold or emitted support.")
    full = original[: start + 1] + (THRESHOLD,) + original[start + 1 :]
    split = tuple(t for a, b in zip(full, full[1:]) for t in (a, sqrt(a * b))) + (full[-1],)
    for edges in (full, split):
        partition = inner._prepare_exit_depth_partition(
            output_edges_mev=edges,
            thickness_g_cm2=1.0,
            stopping_table=stop,
            kernel=kernel,
            options=inner.DepthCrossingQuadrature(),
        )
        if not partition.budget_exceeded or partition.knots_g_cm2:
            raise ValueError("The complete threshold grid would change the depth policy.")
    # Keep the entire threshold-crossing bin as a balance check. CSDA cannot
    # raise exit energy above the maximum of every retained birth PDF.
    return full[start : end + 2], split[2 * start : 2 * (end + 1) + 1], emitted_max


def _post(row: Row) -> float:
    edges = row["edges_mev"]
    return fsum(
        y * max(0.0, b - max(a, THRESHOLD))
        for a, b, y in zip(edges[:-1], edges[1:], row["density_per_mev"], strict=True)
    )


def _compare(original: Row, old_fine: Row, direct: Row, split: Row) -> Row:
    for r in (old_fine, direct, split):
        for field in (
            "orbit",
            "mode",
            "level",
            "unit",
            "xy_sha256",
            "time_factor",
            "in_response_domain",
        ):
            if r[field] != original[field]:
                raise ValueError(f"Unpaired threshold input: {field}")
    edges = direct["edges_mev"]
    if split["edges_mev"][::2] != edges or edges[1] != THRESHOLD:
        raise ValueError("Not a nested threshold comparison.")
    a, b = direct["counts"], split["counts"]
    if not all(isfinite(x) and x >= 0 for x in (*a, *b)):
        raise ValueError("Invalid threshold count.")
    paired = [fsum(p) for p in zip(b[::2], b[1::2], strict=True)]
    previous = original["edges_mev"].index(edges[0])
    start = old_fine["edges_mev"].index(edges[2])
    # Exact replay of the untouched bins above the one containing the cut.
    for ref, index, values in ((original, previous + 1, a[2:]), (old_fine, start, b[4:])):
        if list(ref["counts"][index : index + len(values)]) != list(values) or any(
            ref["counts"][index + len(values) :]
        ):
            raise ValueError("An unchanged bin or the empty upper tail changed.")
    parent = original["counts"][previous]
    if not all(isclose(fsum(row[:2]), parent, rel_tol=1e-12) for row in (a, paired)):
        raise ValueError("Splitting the threshold bin changed its total.")
    x, y = fsum(a[1:]), fsum(b[2:])

    def percent(v: float) -> float | None:
        return 100 * abs(v - y) / y if y else None

    return dict(
        orbit=original["orbit"],
        mode=original["mode"],
        level=original["level"],
        unit=original["unit"],
        direct=x,
        bisected=y,
        integral_percent=percent(x),
        status="UNSCORED" if x == y == 0 else "PASSED" if y and abs(x - y) / y < 0.01 else "FAILED",
        post81=_post(original),
        post162=_post(old_fine),
        post81_percent=percent(_post(original)),
        post162_percent=percent(_post(old_fine)),
        parent_count=parent,
        rebinned=paired,
        bin_comparison=batch.compare(
            dict(direct, edges_mev=edges[1:], counts=a[1:]),
            dict(split, edges_mev=edges[1:], counts=paired[1:]),
        ),
    )


def _fine(path: Path, digest: str, coarse: list[Row], controls: Row, base_sha: str) -> list[Row]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Unverified 162-bin reference.")
    data = json.loads(raw)
    expected = dict(
        controls,
        schema="radar.stage4.secondary_exit_mission.v1",
        exit_bins=162,
        baseline_sha256=base_sha,
        scripts_sha256=exit_check._scripts(),
        depth_steps=24,
        subdivisions=1,
        baseline_exit_bins=81,
    )
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("Different 162-bin reference controls.")
    job = data["job"]
    for r in job["rows"]:
        for field in ("edges_mev", "window_mev", "native_support_mev"):
            r[field] = tuple(r[field])
    exit_check._comparisons(coarse, job)
    return list(job["rows"])


def _scripts() -> dict[str, str]:
    path = Path(__file__)
    return {**exit_check._scripts(), path.name: sha256(path.read_bytes()).hexdigest()}


def build_report(
    path: Path, digest: str, baseline: Path, base_sha: str, fine: Path, fine_sha: str, workers: int
) -> Row:
    pins, scripts = matrix._pins(), _scripts()
    controls, original, sources = depth._inputs(path, digest, baseline, base_sha, pins)
    refined = _fine(fine, fine_sha, original, controls, base_sha)
    a, b, maximum = _layouts()
    jobs = []
    for edges in (a, b):
        start = perf_counter()
        job = _fold(sources, edges, workers)
        if job["physical_response_calls"] != 3896 or job["energies_sha256"] != depth.ENTRANCE:
            raise ValueError("Changed incident GL4 inventory.")
        jobs.append(dict(job, elapsed_s=perf_counter() - start))
    if pins != matrix._pins() or scripts != _scripts():
        raise ValueError("Changed inputs or implementation during transport.")
    indexes = [
        {depth._key(r): r for r in rr}
        for rr in (original, refined, jobs[0]["rows"], jobs[1]["rows"])
    ]
    if any(len(idx) != 12 or idx.keys() != indexes[0].keys() for idx in indexes):
        raise ValueError("Incomplete threshold comparison.")
    comparisons = [
        _compare(indexes[0][k], indexes[1][k], indexes[2][k], indexes[3][k])
        for k in sorted(indexes[0])
    ]
    controls.pop("exit_bins")
    return dict(
        controls,
        schema="radar.stage4.secondary_threshold_mission.v1",
        scripts_sha256=scripts,
        baseline_sha256=base_sha,
        fine_sha256=fine_sha,
        workers=workers,
        depth_steps=24,
        depth_budget_exceeded=True,
        depth_crossings=0,
        max_depth_knots=128,
        threshold_mev=THRESHOLD,
        shield_g_cm2=1.0,
        subdivisions=1,
        maximum_pdf_energy_mev=maximum,
        original_upper_mev=batch.exit_grid(False)[1][-1],
        scope="One represented generation. Recompute the threshold bin and all higher "
        "bins up to the first original edge above every birth PDF. Retain the full "
        "grid depth fallback. Not a dose or SEE estimate.",
        jobs=jobs,
        comparisons=comparisons,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matrix", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--baseline-sha256", default=depth.BASELINE)
    cli.add_argument("--fine", type=Path, required=True)
    cli.add_argument("--fine-sha256", default=FINE_SHA)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new report path.")
    result = build_report(
        args.matrix,
        args.sha256,
        args.baseline,
        args.baseline_sha256,
        args.fine,
        args.fine_sha256,
        args.workers,
    )
    write_new_json_report(args.output, result)
    for item in result["comparisons"]:
        print(
            item["orbit"],
            item["mode"],
            item["level"],
            item["status"],
            item["bisected"],
            item["integral_percent"],
            item["post81_percent"],
            item["post162_percent"],
        )
