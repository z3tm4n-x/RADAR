"""Bounded GEO proton grid sensitivity on pinned, truly re-evaluated sources.

No physical operator is changed. The default secondary operator retains its
unresolved incident/depth quadrature warnings, even if a grid pair changes <1%.
Run one mode/phase per process; an external timeout is required for a hard
wall-clock limit. --max-seconds is checked between and after cases only.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import asdict
import hashlib
from math import fsum, isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode, SpectrumCompleteness
from radar.gcr.shielding import calculate_gcr_proton_shielding_spectrum
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.proton_al_secondary import (
    PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON, PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON,
    PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON, PROTON_AL_SECONDARY_INCIDENT_BIN_QUADRATURE_REASON,
    PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
)
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables
from radar.validation.proton_grid_metrics import (
    bin_average_fixed_window_metrics, build_fixed_window_centers,
    point_source_trapezoid_integral,
)
from radar.validation.proton_grid_sources import load_proton_grid_sources
from radar.validation.report_io import write_new_json_report
from radar.validation.source_grid_matrix import compare_value

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_COUNTS = (81, 162, 324)
LEVELS = (1, 2, 4)
SHIELD = 0.1


def case_plan(phase: str) -> tuple[tuple[int, int], ...]:
    if phase == "primary":
        return tuple((level, count) for level in LEVELS for count in OUTPUT_COUNTS)
    if phase == "default-secondary":
        # Two independent axes, NOT a completed 3-level secondary convergence ladder.
        return ((2, 81), (4, 81), (4, 162))
    raise ValueError("Unknown bounded proton probe phase.")


def output_grids() -> tuple[dict[int, tuple[float, ...]], tuple[float, float], dict[str, Any]]:
    old_edges = log_bin_edges_from_centers(DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON)
    requested = (old_edges[0], old_edges[-1])
    grids = {n: build_fixed_window_centers(*requested, n) for n in OUTPUT_COUNTS}
    edges = {n: log_bin_edges_from_centers(x) for n, x in grids.items()}
    # One common, exactly represented intersection for EVERY mode/phase/level.
    # Do not extend an ordinate outside its actual reported bin support.
    window = (max(e[0] for e in edges.values()), min(e[-1] for e in edges.values()))
    return grids, window, {
        "requested_outer_edges_mev": requested,
        "comparison_window_mev": window,
        "comparison_window_policy": "intersection_of_all_actual_81_162_324_output_domains",
        "new_log_uniform_baseline_not_the_old_nonuniform_81_grid": True,
        "derived_edges_mev": {str(n): e for n, e in edges.items()},
        "output_centers_mev": {str(n): x for n, x in grids.items()},
        "actual_outer_edges_bitwise_equal": len({(e[0], e[-1]) for e in edges.values()}) == 1,
        "source_grid_remapped": False,
    }


def _validate_component(source: Spectrum1D, output: Spectrum1D) -> None:
    for field in ("assessment_mode", "quantity", "x_unit", "y_unit",
                  "temporal_basis", "mission_duration_s", "angular_basis"):
        if getattr(source, field) != getattr(output, field):
            raise ValueError(f"Transport changed source semantics: {field}.")
    if output.completeness is not SpectrumCompleteness.INCOMPLETE:
        raise ValueError("The diagnostic must retain incomplete status.")
    if not set(source.incomplete_reasons) <= set(output.incomplete_reasons):
        raise ValueError("Transport discarded inherited warnings.")
    if output.production_contract_violations() != (
        "incomplete spectra cannot be released as production results",
    ):
        raise ValueError("Unexpected output spectrum contract violation.")


def calculate_case(
    source: Spectrum1D, tables: ShieldingNormativeTables, centers: tuple[float, ...],
    window: tuple[float, float], *, level: int, phase: str,
) -> dict[str, Any]:
    before = asdict(source)
    result = calculate_gcr_proton_shielding_spectrum(
        spectrum=source, tables=tables, thickness_g_cm2=SHIELD,
        include_secondary_protons=phase == "default-secondary",
        survival_integration_steps=64, secondary_depth_steps=24,
        proton_output_energy_centers_mev=centers,
    )
    components = {"primary": result.primary, "primary_survived": result.primary_survived}
    if phase == "default-secondary":
        components.update(secondary=result.secondary, total=result.total)
        params = dict(result.secondary.transformation_chain[-1].parameters)
        if (params.get("incident_bin_operator") != "point_sample_center_times_derived_log_bin_width"
                or params.get("depth_steps") != "24"
                or params.get("survival_integration_steps") != "64"):
            raise ValueError("The secondary operator differs from the declared diagnostic default.")
        required = {
            PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON,
            PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON,
            PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
            PROTON_AL_SECONDARY_INCIDENT_BIN_QUADRATURE_REASON,
            PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
        }
        if not required <= set(result.secondary.incomplete_reasons):
            raise ValueError("Secondary physical/quadrature warnings were lost.")
        if result.total.y != tuple(a + b for a, b in zip(
            result.primary_survived.y, result.secondary.y, strict=True,
        )):
            raise ValueError("Total does not equal survived primary plus secondary.")
    if any(a > b for a, b in zip(result.primary_survived.y, result.primary.y, strict=True)):
        raise ValueError("Survived primary exceeds primary.")
    records = {}
    for name, spectrum in components.items():
        _validate_component(source, spectrum)
        if spectrum.x != centers or spectrum.bin_edges != result.primary.bin_edges:
            raise ValueError("Component output grids disagree.")
        measures = bin_average_fixed_window_metrics(spectrum, *window)
        if not measures["fully_covered"]:
            raise ValueError("A grid does not cover the fixed comparison window.")
        records[name] = {"spectrum": asdict(spectrum), "measures": measures}
    if asdict(source) != before:
        raise ValueError("Transport mutated its original source.")
    incident_edges = log_bin_edges_from_centers(source.x)
    return {
        "source_level": level, "source_nodes": len(source.x), "output_bins": len(centers),
        "point_source_domain_mev": (source.x[0], source.x[-1]),
        "input_piecewise_linear_integral": point_source_trapezoid_integral(source),
        "legacy_incident_cell_domain_mev": (incident_edges[0], incident_edges[-1]),
        "legacy_incident_cell_weight_sum": fsum(y * (hi - lo) for y, lo, hi in zip(
            source.y, incident_edges, incident_edges[1:], strict=False)),
        "legacy_cell_weight_outside_point_domain": {
            "lower": source.y[0] * max(0., source.x[0] - incident_edges[0]),
            "upper": source.y[-1] * max(0., incident_edges[-1] - source.x[-1]),
            "is_physical_tail_estimate": False,
        },
        "legacy_weight_sum_is_not_the_point_source_integral": True,
        "components": records, "unchanged_source": True,
    }


def comparisons(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(row["source_level"], row["output_bins"]): row for row in cases}
    results = []
    for axis, pairs in (
        ("source", [((a, n), (b, n)) for n in OUTPUT_COUNTS for a, b in ((1, 2), (2, 4))]),
        ("output", [((s, a), (s, b)) for s in LEVELS for a, b in ((81, 162), (162, 324))]),
    ):
        for before_key, after_key in pairs:
            if before_key not in lookup or after_key not in lookup:
                continue
            old, new = lookup[before_key], lookup[after_key]
            for name in old["components"]:
                values = [row["components"][name]["measures"]["covered_window_integral"]
                          for row in (old, new)]
                results.append({"axis": axis, "previous_case": before_key,
                    "refined_case": after_key, "component": name,
                    **compare_value(values[0], values[1], old["input_piecewise_linear_integral"]),
                    "physical_accuracy_claim": False,
                    "secondary_quadrature_closure_claim": False})
    return results


def run_probe(
    sources: Mapping[tuple[int, AssessmentMode], Spectrum1D],
    tables: ShieldingNormativeTables, *, mode: AssessmentMode, phase: str,
    max_seconds: float, clock: Callable[[], float] = perf_counter,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    if not isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("A finite positive between-case time budget is required.")
    plan = case_plan(phase)
    # Validate presence before spending work; no missing source is filled with zeros.
    for level, _ in plan:
        if (level, mode) not in sources:
            raise ValueError(f"Missing actual source level {level}/{mode.value}.")
        if sources[level, mode].assessment_mode is not mode:
            raise ValueError("Mapped source belongs to a different assessment mode.")
    grids, window, grid_record = output_grids()
    started = clock()
    cases = []
    for level, bins in plan:
        if clock() - started > max_seconds:
            raise TimeoutError("Proton probe exceeded its between-case time budget.")
        case_started = clock()
        row = calculate_case(sources[level, mode], tables, grids[bins], window,
                             level=level, phase=phase)
        row["elapsed_s"] = clock() - case_started
        cases.append(row)
        progress(f"{mode.value}/{phase}: source={level}, output={bins}, {row['elapsed_s']:.3f}s")
    if clock() - started > max_seconds:
        raise TimeoutError("Proton probe exceeded its time budget; no complete report issued.")
    return {
        "schema": "radar.stage4.proton-grid-probe.v1", "mode": mode.value, "phase": phase,
        "shield_g_cm2": SHIELD, "grids": grid_record, "cases": cases,
        "comparisons": comparisons(cases), "elapsed_s": clock() - started,
        "source_records": {str(level): asdict(sources[level, mode])
                           for level in sorted({s for s, _ in plan})},
        "status": "INCOMPLETE", "normative_export_allowed": False,
        "stage4_complete": False, "physical_accuracy_verified": False,
        "secondary_quadrature_convergence_verified": False,
        "production_defaults_changed": False, "implicit_time_factor_applied": False,
        "secondary_operator": "legacy_default_point_cell_weights_depth24" if phase == "default-secondary"
                              else "not_evaluated_no_zero_secondary_claim",
        "full_secondary_three_level_convergence_claim": False,
        "survival_integration_steps": 64, "max_seconds_between_cases": max_seconds,
    }


def _pins(source_report: Path) -> dict[str, str]:
    files = set((ROOT / "src/radar").rglob("*.py"))
    files.update(p for p in (ROOT / "src/radar/data/normative").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts)
    files.update((Path(__file__).resolve(), source_report.resolve()))
    return {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--mode", choices=("peak", "cumulative"), required=True)
    parser.add_argument("--phase", choices=("primary", "default-secondary"), required=True)
    parser.add_argument("--max-seconds", type=float, default=600.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new exclusive report file")
    if not isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("--max-seconds must be finite and positive")
    before = _pins(args.source_report)
    bundle = load_proton_grid_sources(args.source_report, args.source_sha256)
    result = run_probe(bundle.sources, load_normative_shielding_tables(include_hze=False),
                       mode=AssessmentMode(args.mode), phase=args.phase, max_seconds=args.max_seconds)
    after = _pins(args.source_report)
    if before != after:
        raise RuntimeError("Code or data changed during the probe; no report issued.")
    result.update(source_metadata=dict(bundle.metadata), input_sha256=before, hashes_unchanged=True)
    write_new_json_report(args.output, result)
    print(f"Report: {args.output}; SHA256={hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
