"""Step 4.5: double base steps or bisect every depth panel, fixed entrance GL4."""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.proton_al_secondary import DepthCrossingQuadrature
from radar.shielding.resources import PROTON_AL_RANGE_RESOURCE
from radar.validation import proton_grid_sources as saved
from radar.validation import source_grid_matrix as matrix
from radar.validation.report_io import write_new_json_report
from scripts import check_secondary_gl4_mission45 as gl4
from scripts import check_secondary_mission45 as centre
from scripts import secondary_depth_bisection as halves
from scripts import stage4_secondary_batch_operator as batch
from scripts.stage4_secondary_batch_operator import Row
from scripts.stage4_secondary_panel_batch import panel_weights

BASELINE = "125651816fbc62e1e22cc0ad743fa5dc25246e1f25e5b734a3e2a2bf7d0d40fd"
ENTRANCE = "d5db893489982fb7e5bc79ba79fc42db54c020c3217afc3329febbf1c15ff6ed"
OLD_BATCH = "a9638029ec5605078f9f11f6626f35e43ec1d5f88d79c16c60a946a59d6bda50"


def _scripts() -> dict[str, str]:
    pins = gl4._scripts()
    for path in (Path(__file__), Path(halves.__file__)):
        pins[path.name] = sha256(path.read_bytes()).hexdigest()
    return pins


def _baseline(path: Path, digest: str, controls: Row) -> list[Row]:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Depth-24 GL4 report SHA256 mismatch.")
    base = json.loads(payload)
    scripts = gl4._scripts()
    if digest == BASELINE:
        # ca43459: identical batch before exposing the depth_steps keyword.
        scripts["stage4_secondary_batch_operator.py"] = OLD_BATCH
    expected = dict(
        controls,
        schema="radar.stage4.secondary_gl4_mission.v1",
        depth_steps=24,
        scripts_sha256=scripts,
    )
    if any(base.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected baseline controls, inputs or implementation.")
    job = base["job"]
    if (
        job["shield_g_cm2"] != centre.AL
        or job["depth_budget_exceeded"] is not True
        or job["depth_crossings"] != 0
        or job["physical_response_calls"] != 11282
        or len(job["rows"]) != 24
    ):
        raise ValueError("Unexpected depth-24 transport or partition.")
    rows = [r for r in job["rows"] if r["subdivisions"] == 1]
    for r in rows:
        for field in ("edges_mev", "window_mev", "native_support_mev"):
            r[field] = tuple(r[field])
        if r["distinct_response_grid"] != 3896 or r["edges_mev"] != log_bin_edges_from_centers(OUT):
            raise ValueError("Unexpected GL4 domain.")
        centre._comparison(r, r)
    return rows


def _key(row: Row) -> tuple[str, str, int]:
    return row["orbit"], row["mode"], row["level"]


def _compare(coarse: list[Row], job: Row, *, axis: str = "depth") -> list[Row]:
    if (
        job["depth_budget_exceeded"] is not True
        or job["depth_crossings"] != 0
        or job["shield_g_cm2"] != centre.AL
        or job["energies_sha256"] != ENTRANCE
        or job["physical_response_calls"] != 3896
    ):
        raise ValueError("Changed depth partition policy or entrance GL4 grid.")
    by_key = {_key(r): r for r in coarse}
    if (
        len(coarse) != 12
        or len(by_key) != 12
        or len(job["rows"]) != 12
        or set(by_key) != {_key(r) for r in job["rows"]}
    ):
        raise ValueError("Missing or repeated transport comparison.")
    comparisons = []
    for b in job["rows"]:
        a = by_key[_key(b)]
        for k, v in b.items():
            if k not in ("counts", "integral", "density_per_mev") and a[k] != v:
                raise ValueError(f"Non-{axis} mismatch: {k}")
        comparisons.append(dict(centre._comparison(a, b), axis=axis, level=b["level"]))
    return comparisons


def _inputs(
    path: Path,
    digest: str,
    baseline: Path,
    base_sha: str,
    pins: dict[str, str],
) -> tuple[Row, list[Row], list[Row]]:
    """Same authenticated 24-step, 81-bin reference for both refinement axes."""
    tables = {name: pins["src/radar/data/normative/" + name] for name in centre.RESOURCES}
    if (
        tables[PROTON_AL_RANGE_RESOURCE] != centre.CATIMA_AL
        or DepthCrossingQuadrature().max_depth_knots != 128
    ):
        raise ValueError("Changed stopping table or depth crossing budget.")
    controls = dict(
        status="INCOMPLETE",
        normative_export_allowed=False,
        physical_accuracy_verified=False,
        matrix_sha256=digest,
        tables_sha256=tables,
        source=OST_GCR_SOURCE_VERSION,
        access=MISSION_ACCESS_VERSION,
        mission_seconds=157788000,
        time_multiplier="none",
        grid="guards",
        source_levels=[2, 4],
        exit_bins=len(OUT),
        survival_steps=64,
        reaction_maximum_mev=200,
        mt3_policy="legacy_complete_mapped_output_bin_or_unity",
    )
    coarse = _baseline(baseline, base_sha, controls)
    raw = saved._read_report(path, digest, saved.MAX_COMPRESSED_BYTES, saved.MAX_DECODED_BYTES)
    sources = centre._extract(raw, True, pins)
    del raw
    rows = [dict(r, measure="common_gl4", window_mev=(r["x"][0], r["x"][-1])) for r in sources]
    if len(coarse) != 12 or {_key(r): r["xy_sha256"] for r in coarse} != {
        _key(r): r["xy_sha256"] for r in rows
    }:
        raise ValueError("Changed orbital spectra or incomplete roster.")
    return controls, coarse, rows


def build_report(
    path: Path,
    digest: str,
    baseline: Path,
    base_sha: str,
    workers: int,
    *,
    bisect_panels: bool = False,
) -> Row:
    if type(bisect_panels) is not bool:
        raise ValueError("Select exactly one depth refinement.")
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Expected 1 to 6 workers.")
    pins, scripts = matrix._pins(), _scripts()
    controls, coarse, rows = _inputs(path, digest, baseline, base_sha, pins)
    sampler: batch.Sampler
    if bisect_panels:
        sampler = partial(halves.sample, workers=workers)
        steps = 24
    else:
        sampler = batch._serial if workers == 1 else partial(gl4._sample, workers=workers)
        steps = 48
    start = perf_counter()
    job = batch.job(
        rows,
        centre.AL,
        preflight=False,
        builder=panel_weights,
        depth_steps=steps,
        sampler=sampler,
    )
    elapsed = perf_counter() - start
    if pins != matrix._pins() or scripts != _scripts():
        raise ValueError("Transport inputs or code changed during execution.")
    return dict(
        controls,
        schema="radar.stage4.secondary_depth_mission.v1",
        scripts_sha256=scripts,
        depth24_sha256=base_sha,
        workers=workers,
        transport_seconds=elapsed,
        baseline_depth_steps=24,
        depth_steps=steps,
        refinement="bisect_all_actual_panels" if bisect_panels else "double_base_steps",
        depth_panel_subdivisions=2 if bisect_panels else 1,
        max_depth_knots=128,
        subdivisions=1,
        scope="GCR secondary protons, one generation; depth refinement only. "
        "Mapped incident knots retained. No exit grid or MT3 support refinement.",
        job=job,
        comparisons=_compare(coarse, job),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matrix", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--baseline-sha256", default=BASELINE)
    cli.add_argument(
        "--bisect-panels",
        action="store_true",
        help="Keep 24 base steps and split every resulting physical interval in two.",
    )
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new report path.")
    report = build_report(
        args.matrix,
        args.sha256,
        args.baseline,
        args.baseline_sha256,
        args.workers,
        bisect_panels=args.bisect_panels,
    )
    write_new_json_report(args.output, report)
    for row in report["comparisons"]:
        print(
            row["orbit"],
            row["mode"],
            row["level"],
            row["status"],
            row["integral_percent"],
            len(row["failed_bins"]),
        )
