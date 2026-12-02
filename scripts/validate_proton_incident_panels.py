"""Bounded batch check of original-source secondary proton integration.

Both temporal modes and all three existing source levels share ONLY the
source-independent transport response. No source remapping or time scaling.
External process watchdogs are required for a hard wall-clock limit.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

from radar.core.types import AssessmentMode
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.proton_al_secondary import DepthCrossingQuadrature
from radar.shielding.proton_incident_panels import (
    IncidentPanelQuadrature, calculate_secondary_panel_spectra,
)
from radar.shielding.resources import load_normative_shielding_tables
from radar.validation.proton_grid_metrics import (
    bin_average_fixed_window_metrics, point_source_trapezoid_integral,
)
from radar.validation.proton_grid_sources import load_proton_grid_sources, spectrum_from_json
from radar.validation.report_io import write_new_json_report
from radar.validation.source_grid_matrix import compare_value

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    AssessmentMode.PEAK: (
        "outputs/validation/proton_grid_secondary_peak_20261201.json",
        "cb9a7d457416a2a47b8f186b46b7af5f458290f08687698c0c3abe00924de977",
    ),
    AssessmentMode.CUMULATIVE: (
        "outputs/validation/proton_grid_secondary_cumulative_20261201.json",
        "21bbff650aa759b90fa465c4facf72fcf09c27339566e5f9880a422e89c5622e",
    ),
}
ORDER = tuple((level, mode) for level in (1, 2, 4) for mode in AssessmentMode)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _references() -> dict[AssessmentMode, dict[str, Any]]:
    result = {}
    for mode, (name, expected) in REFERENCES.items():
        path = ROOT / name
        if sha(path) != expected:
            raise ValueError("Pinned legacy secondary reference was changed.")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["mode"] != mode.value or record["phase"] != "default-secondary":
            raise ValueError("Wrong comparison reference mode/phase.")
        result[mode] = record
    return result


def _pins(matrix: Path) -> dict[str, str]:
    paths = set((ROOT / "src/radar").rglob("*.py"))
    paths.update(p for p in (ROOT / "src/radar/data/normative").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts)
    paths.update((Path(__file__).resolve(), matrix.resolve()))
    paths.update(ROOT / p for p, _ in REFERENCES.values())
    return {p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p): sha(p)
            for p in sorted(paths)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", required=True, type=Path)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--subdivisions", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--depth-steps", type=int, choices=(24, 48, 96), default=24)
    parser.add_argument("--max-responses", type=int, default=8192)
    parser.add_argument("--depth-partition-strategy", choices=(
        "shared_legacy", "per_output_bin_active_cells",
    ), default="shared_legacy")
    parser.add_argument("--max-bin-responses", type=int, default=1_000_000)
    parser.add_argument("--max-depth-samples", type=int, default=100_000_000)
    parser.add_argument("--max-depth-knots", type=int, default=128)
    parser.add_argument("--max-seconds", type=float, default=600.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The report path must be new; no artifact is overwritten.")
    if not isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("The completion time budget must be finite and positive.")
    options = IncidentPanelQuadrature(
        subdivisions=args.subdivisions, max_response_evaluations=args.max_responses,
        depth_partition_strategy=args.depth_partition_strategy,
        max_bin_response_evaluations=args.max_bin_responses, max_depth_samples=args.max_depth_samples,
    )
    depth_options = DepthCrossingQuadrature(max_depth_knots=args.max_depth_knots)
    pins = _pins(args.source_report)
    references = _references()
    bundle = load_proton_grid_sources(args.source_report, args.source_sha256)
    sources = tuple(bundle.sources[key] for key in ORDER)
    before_sources = tuple(asdict(s) for s in sources)
    grids = [r["grids"] for r in references.values()]
    if grids[0] != grids[1]:
        raise ValueError("Reference modes use different output geometry.")
    centers = tuple(grids[0]["output_centers_mev"]["81"])
    window = tuple(grids[0]["comparison_window_mev"])
    for (level, mode), source in zip(ORDER, sources, strict=True):
        if level in (2, 4) and source != spectrum_from_json(
            references[mode]["source_records"][str(level)],
        ):
            raise ValueError("Source does not exactly reproduce the legacy reference.")
    tables = load_normative_shielding_tables(include_hze=False)
    print(f"Starting shared vector response for {len(sources)} sources, "
          f"panels x{args.subdivisions}, depth steps {args.depth_steps}",
          flush=True)
    start = perf_counter()
    batch = calculate_secondary_panel_spectra(
        sources=sources, stopping_table=tables.proton_al_range,
        kernel=tables.secondary_proton_kernel, thickness_g_cm2=.1,
        output_energy_centers_mev=centers, options=options,
        depth_steps=args.depth_steps, survival_integration_steps=64,
        depth_quadrature=depth_options,
    )
    elapsed = perf_counter() - start
    if elapsed > args.max_seconds:
        raise TimeoutError("Batch exceeded the completion budget; no complete report issued.")
    if tuple(asdict(s) for s in sources) != before_sources or len(batch.spectra) != len(sources):
        raise ValueError("Batch changed the source records or output cardinality.")
    cases: list[dict[str, Any]] = []
    for (level, mode), source, output in zip(ORDER, sources, batch.spectra, strict=True):
        for field in ("assessment_mode", "quantity", "x_unit", "y_unit", "temporal_basis",
                      "angular_basis", "mission_duration_s"):
            if getattr(source, field) != getattr(output, field):
                raise ValueError(f"Batch changed source mode/unit semantics: {field}.")
        if output.production_contract_violations() != (
            "incomplete spectra cannot be released as production results",
        ) or not set(source.incomplete_reasons) <= set(output.incomplete_reasons):
            raise ValueError("Output contract or inherited warnings changed.")
        if output.x != centers or output.bin_edges != log_bin_edges_from_centers(centers):
            raise ValueError("Output grid changed.")
        if output.transformation_chain[:-1] != source.transformation_chain:
            raise ValueError("Output no longer matches its paired source transformation chain.")
        metrics = bin_average_fixed_window_metrics(output, *window)
        if not metrics["fully_covered"]:
            raise ValueError("Output does not cover the fixed comparison window.")
        legacy = None
        if level in (2, 4):
            old = next(c for c in references[mode]["cases"]
                       if c["source_level"] == level and c["output_bins"] == 81)
            old_value = old["components"]["secondary"]["measures"]["covered_window_integral"]
            legacy = compare_value(old_value, metrics["covered_window_integral"],
                                   old["input_piecewise_linear_integral"])
        cases.append({"source_level": level, "mode": mode.value, "source_nodes": len(source.x),
                      "input_piecewise_linear_integral": point_source_trapezoid_integral(source),
                      "source": asdict(source), "spectrum": asdict(output), "metrics": metrics,
                      "difference_from_legacy_not_physical_accuracy": legacy})
        print(level, mode.value, metrics["covered_window_integral"], flush=True)
    indexed = {(c["source_level"], c["mode"]): c for c in cases}
    source_comparisons = []
    for mode in AssessmentMode:
        for left, right in ((1, 2), (2, 4)):
            a, b = (indexed[n, mode.value]["metrics"]["covered_window_integral"] for n in (left, right))
            source_comparisons.append({"mode": mode.value, "source_levels": (left, right),
                **compare_value(a, b, indexed[left, mode.value]["input_piecewise_linear_integral"])})
    if pins != _pins(args.source_report):
        raise RuntimeError("Calculation code/data changed; no report issued.")
    report = {
        "schema": "radar.stage4.secondary-source-panels.v1", "cases": cases,
        "source_comparisons": source_comparisons, "diagnostics": batch.diagnostics,
        "source_metadata": dict(bundle.metadata), "options": asdict(options),
        "output_centers": centers, "comparison_window": window, "shield_g_cm2": .1,
        "depth_steps": args.depth_steps, "survival_integration_steps": 64, "elapsed_s": elapsed,
        "depth_options": asdict(depth_options),
        "input_sha256": pins, "hashes_unchanged": True, "status": "INCOMPLETE",
        "source_grids_remapped": False, "implicit_time_factor_applied": False,
        "physical_accuracy_verified": False, "depth_quadrature_convergence_verified": False,
        "normative_export_allowed": False, "stage4_complete": False,
        "production_defaults_changed": False,
    }
    write_new_json_report(args.output, report)
    print(f"Report: {args.output}; SHA256={sha(args.output)}", flush=True)


if __name__ == "__main__":
    main()
