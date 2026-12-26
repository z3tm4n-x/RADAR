"""Step 4.5: separate the GCR input grid and entrance GL4 refinements at 1 g/cm²."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from math import isclose
from pathlib import Path
from time import perf_counter

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.core.types import AssessmentMode
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.proton_al_secondary import SecondaryProtonKernel
from radar.shielding.resources import PROTON_AL_RANGE_RESOURCE
from radar.validation import proton_grid_sources as saved
from radar.validation import source_grid_matrix as matrix
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS
from scripts import check_secondary_mission45 as centre
from scripts import stage4_secondary_batch_operator as batch
from scripts import stage4_secondary_panel_batch as panels
from scripts.stage4_secondary_batch_operator import Row

_response: batch.Response


def _init_worker(response: batch.Response) -> None:
    global _response
    _response = response


def _evaluate(energy: float) -> batch.Sample:
    r = _response(entrance_energy_mev=energy)
    return energy, r.counts, r.attenuation_missing


def _sample(response: batch.Response, energies: list[float], *, workers: int) -> Iterator[batch.Sample]:
    start = perf_counter()
    print(f"{len(energies)} distinct energies, {workers} workers", flush=True)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(response,)) as pool:
        for i, sample in enumerate(pool.map(_evaluate, energies, chunksize=2), 1):
            yield sample
            if i % 200 == 0 or i == len(energies):
                print(f"{i}/{len(energies)} in {perf_counter()-start:.1f} s", flush=True)


def _joint(
    rows: list[Row], d: float, stop: ProtonAlRangeEnergyTable,
    kernel: SecondaryProtonKernel,
) -> tuple[batch.Weights, list[Row]]:
    weights: batch.Weights = {}
    ledger: list[Row] = []
    size = len(rows) // 2
    if not size or rows[:size] != rows[size:]:
        raise ValueError("Both GL4 passes must use identical incident spectra.")
    for n in (1, 2):
        samples, books = panels.panel_weights(rows[:size], d, stop, kernel, subdivisions=n)
        offset = len(ledger)
        for e, entries in samples.items():
            weights.setdefault(e, []).extend((offset+i, w) for i, w in entries)
        ledger.extend(dict(book, distinct_response_grid=len(samples)) for book in books)
    for x, y in zip(ledger[:size], ledger[size:], strict=True):
        for key in ("incident_point_integral", "in_response_domain",
                    "of_which_entrance_above_reaction_max", "outside_panel_range_domain",
                    "entire_panel_path_outside_reaction_support"):
            if not isclose(x[key], y[key], rel_tol=4e-14):
                raise ValueError("Bisection changed the entrance domain or its integral.")
    return weights, ledger


def _comparisons(rows: list[Row]) -> list[Row]:
    index = {(r["orbit"], r["mode"], r["level"], r["subdivisions"]): r for r in rows}
    if len(index) != 24 or len(rows) != 24:
        raise ValueError("Incomplete or duplicated GL4 matrix.")
    results = []
    for case in STAGE4_REFERENCE_SCENARIOS:
        for mode in AssessmentMode:
            for axis, fixed, p, q in (
                ("source", 1, (2, 1), (4, 1)), ("source", 2, (2, 2), (4, 2)),
                ("quadrature", 2, (2, 1), (2, 2)), ("quadrature", 4, (4, 1), (4, 2)),
            ):
                a, b = index[case.name, mode.value, *p], index[case.name, mode.value, *q]
                if (a["window_mev"] != b["window_mev"]
                        or (axis == "quadrature" and a["xy_sha256"] != b["xy_sha256"])):
                    raise ValueError("Inconsistent source or entrance window.")
                results.append(dict(centre._comparison(a, b), axis=axis, fixed=fixed))
    return results


def _scripts() -> dict[str, str]:
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in map(
        Path, (__file__, centre.__file__, panels.__file__, batch.__file__))}


def build_report(path: Path, digest: str, workers: int) -> Row:
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Expected 1 to 6 workers.")
    scripts, pins = _scripts(), matrix._pins()
    tables = {name: pins["src/radar/data/normative/" + name] for name in centre.RESOURCES}
    if tables[PROTON_AL_RANGE_RESOURCE] != centre.CATIMA_AL:
        raise ValueError("Expected Stage 4 CATIMA Al proton range.")
    raw = saved._read_report(path, digest, saved.MAX_COMPRESSED_BYTES, saved.MAX_DECODED_BYTES)
    rows = centre._extract(raw, True, pins)
    del raw
    if any(r["nodes"] != {2: 449, 4: 609}[r["level"]] for r in rows):
        raise ValueError("Unexpected guarded GCR energy grids.")
    inputs = [dict(r, measure="common_gl4", window_mev=(r["x"][0], r["x"][-1])) for r in rows]
    start = perf_counter()
    job = batch.job(inputs * 2, centre.AL, preflight=False, builder=_joint,
                    sampler=batch._serial if workers == 1 else partial(_sample, workers=workers))
    elapsed = perf_counter() - start
    if pins != matrix._pins() or scripts != _scripts():
        raise ValueError("Input data or implementation changed during transport.")
    return dict(
        schema="radar.stage4.secondary_gl4_mission.v1", status="INCOMPLETE",
        normative_export_allowed=False, physical_accuracy_verified=False, matrix_sha256=digest,
        scripts_sha256=scripts, tables_sha256=tables, workers=workers, transport_seconds=elapsed,
        source=OST_GCR_SOURCE_VERSION, access=MISSION_ACCESS_VERSION,
        mission_seconds=157788000, time_multiplier="none", grid="guards", source_levels=[2, 4],
        exit_bins=len(OUT), depth_steps=24, survival_steps=64, reaction_maximum_mev=200,
        mt3_policy="legacy_complete_mapped_output_bin_or_unity",
        scope="GCR secondary protons only; one generation, no CM-to-LAB. Linear point sources. "
              "Common entrance GL4 panels; identical parent support on bisection. "
              "No depth or exit-bin refinement. fixed = subdivisions for source comparison, "
              "source level for quadrature comparison.",
        job=job, comparisons=_comparisons(job["rows"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matrix", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new report path.")
    report = build_report(args.matrix, args.sha256, args.workers)
    write_new_json_report(args.output, report)
    for row in report["comparisons"]:
        print(row["orbit"], row["mode"], row["axis"], row["fixed"], row["status"],
              row["integral_percent"], len(row["failed_bins"]))
