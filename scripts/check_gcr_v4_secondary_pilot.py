"""One fixed v4 LEO proton secondary-fluence comparison; no production writes.

Use --cost-only to time stratified, genuine vector responses without making
a partial spectrum. For a full run use an external wall-clock timeout.
"""

from __future__ import annotations

import argparse
import gzip
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

from check_gcr_v4_proton_density import WINDOW, sources, window_integral
from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
from radar.core.types import AssessmentMode, SpectrumCompleteness
from radar.shielding import proton_al_secondary as inner
from radar.shielding import proton_incident_panels as panels
from radar.shielding.proton_al import load_proton_al_range_energy_table, log_bin_edges_from_centers
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables
from radar.validation.report_io import write_new_json_report
from radar.validation.source_grid_matrix import refine_grid

SOURCE_SHA256 = "11f5a618e924662052f84b6ad045ba43012217b9cfeda2b578033aedb2eb47c3"
ORIGINAL_PANEL_1_INTEGRAL = 1403.9414287769416
CASE = "LEO 400/400 km, 51.6 deg, Kp 3, 2026/5 OST v4, cumulative GCR H"


def historical_tables() -> ShieldingNormativeTables:
    """Replay the pinned pre-CATIMA LEO panel counts, not a current RADAR run."""
    al = (Path(__file__).resolve().parents[1] / "src/radar/validation/reference/workbook"
          / "proton_al_range.csv")
    if sha256(al.read_bytes()).hexdigest() != (
        "1fd8ccf7517e65dcc98535d361906d7910e56260b4f9016f157c70548e67fca6"
    ):
        raise ValueError("Unexpected historical LEO proton range table.")
    return replace(load_normative_shielding_tables(include_hze=False),
                   proton_al_range=load_proton_al_range_energy_table(al))


def run(*, cost_only: bool, subdivisions: int = 1, panel_only: bool = False) -> dict[str, object]:
    t = historical_tables()
    s = sources(2)["LEO", AssessmentMode.CUMULATIVE]
    stop, kernel = t.proton_al_range, t.secondary_proton_kernel
    xs = kernel.nonelastic_cross_section
    if xs is None or len(s.x) != 161 or (s.x[0], s.x[-1]) != WINDOW:
        raise ValueError("The fixed input grid or the required attenuation data changed.")
    if type(subdivisions) is not int or subdivisions not in (1, 2):
        raise ValueError("This fixed pilot supports GL4 subdivisions 1 and 2 only.")
    limit = {1: 944, 2: 1884}[subdivisions]
    options = panels.IncidentPanelQuadrature(
        subdivisions=subdivisions, max_response_evaluations=limit
    )
    edges = log_bin_edges_from_centers(s.x)
    knots = inner._active_cell_incident_energy_knots(kernel=kernel, stopping_table=stop)
    if knots != inner._secondary_incident_energy_knots(kernel=kernel, stopping_table=stop):
        raise ValueError("The two operators no longer share the inner incident/depth knots.")
    boundaries = inner._point_source_quadrature_boundaries(
        source_nodes=s.x, incident_energy_knots=knots, stopping_table=stop, thickness_g_cm2=1.0
    )
    plan, _ = panels._prepare_panels((s,), boundaries, stop, kernel, 1.0, options)
    energies = sorted({e for p in plan for e, _, _ in p.samples})
    if len(energies) != limit:
        raise ValueError(
            f"Expected {limit} response energies; got {len(energies)}. Re-estimate the job."
        )
    report: dict[str, object] = {
        "case": CASE,
        "shield_g_cm2": 1.0,
        "input_and_output_nodes": 161,
        "common_window_mev": WINDOW,
        "depth_steps": 24,
        "survival_steps": 64,
        "depth_policy": "shared_legacy",
        "incident_panel_subdivisions": subdivisions,
        "planned_vector_responses": len(energies),
        "source_xy_sha256": sha256(
            json.dumps((s.x, s.y), separators=(",", ":")).encode()
        ).hexdigest(),
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "convergence_proved": False,
    }
    if report["source_xy_sha256"] != SOURCE_SHA256:
        raise ValueError("The fixed v4 source differs from the original pilot.")
    if cost_only:
        optical = inner._build_nonelastic_optical_depth_table(
            stopping_table=stop, cross_section_table=xs
        )
        depth = inner._prepare_exit_depth_partition(
            output_edges_mev=edges,
            thickness_g_cm2=1.0,
            stopping_table=stop,
            kernel=kernel,
            options=inner.DepthCrossingQuadrature(),
        )
        # Mid-rank energy in 16 equal-count strata. No extrapolation of physics
        # from samples, and no partial spectrum. Estimate is wall-clock only.
        started = perf_counter()
        elapsed = []
        for i in range(16):
            e = energies[len(energies) * (2 * i + 1) // 32]
            timer = perf_counter()
            inner._single_incident_secondary_response(
                entrance_energy_mev=e,
                output_centers_mev=s.x,
                output_edges_mev=edges,
                thickness_g_cm2=1.0,
                depth_steps=24,
                survival_integration_steps=64,
                stopping_table=stop,
                kernel=kernel,
                optical_depth_table=optical,
                incident_energy_knots=knots,
                exit_depth_knots_g_cm2=depth.knots_g_cm2,
                reuse_birth_survival_partition=True,
            )
            elapsed.append(perf_counter() - timer)
        report.update(
            sample_count=len(elapsed),
            sample_wall_s=perf_counter() - started,
            estimated_kernel_wall_s=fsum(elapsed) / len(elapsed) * len(energies),
            estimate_not_upper_bound=True,
            no_spectrum_evaluated=True,
        )
        return report
    started = perf_counter()
    direct = (
        None
        if panel_only
        else inner.calculate_secondary_proton_spectrum_through_al(
            incident_spectrum=s,
            stopping_table=stop,
            kernel=kernel,
            thickness_g_cm2=1.0,
            output_energy_centers_mev=s.x,
            depth_steps=24,
            survival_integration_steps=64,
        )
    )
    baseline = None if direct is None else window_integral(direct)
    if baseline is not None and not isclose(baseline, 1475.4973895584517, rel_tol=2e-11):
        raise ValueError("Ordinary operator no longer replays the saved 161-node matrix result.")
    alt = panels.calculate_secondary_panel_spectra(
        sources=(s,),
        stopping_table=stop,
        kernel=kernel,
        thickness_g_cm2=1.0,
        output_energy_centers_mev=s.x,
        options=options,
        depth_steps=24,
        survival_integration_steps=64,
    )
    (panel,) = alt.spectra
    if (
        s.x != panel.x
        or panel.bin_edges != edges
        or s.y_unit != panel.y_unit
        or s.mission_duration_s != panel.mission_duration_s
        or s.assessment_mode != panel.assessment_mode
        or (direct is not None and (direct.x != s.x or direct.bin_edges != edges))
        or panel.completeness is not SpectrumCompleteness.INCOMPLETE
        or alt.diagnostics["response_evaluations"] != len(energies)
    ):
        raise ValueError("Compared result provenance or response count differs.")
    integrated = window_integral(panel)
    window_counts = tuple(
        y * max(0.0, min(upper, WINDOW[1]) - max(lower, WINDOW[0]))
        for y, lower, upper in zip(panel.y, edges[:-1], edges[1:], strict=True)
    )
    if not isclose(fsum(window_counts), integrated, rel_tol=1e-14):
        raise ValueError("Saved bin counts do not reproduce the fixed-window integral.")
    if direct is not None and baseline is not None:
        l1 = fsum(
            abs(a - b) * max(0.0, min(upper, WINDOW[1]) - max(lower, WINDOW[0]))
            for a, b, lower, upper in zip(direct.y, panel.y, edges[:-1], edges[1:], strict=True)
        )
        report.update(
            default_integral_cm2=baseline,
            signed_relative_to_default=(integrated - baseline) / baseline,
            normalized_l1_relative_to_default=l1 / baseline,
        )
    report.update(
        panel_integral_cm2=integrated,
        panel_bin_counts_in_common_window_cm_minus2=window_counts,
        output_edges_mev=edges,
        default_operator_recomputed=direct is not None,
        elapsed_s=perf_counter() - started,
        panel_details={
            k: alt.diagnostics[k]
            for k in (
                "panel_count",
                "response_evaluations",
                "omitted_unsupported_intervals",
                "depth_partition_budget_exceeded",
                "unresolved_response_resolution_panels",
                "depth_output_crossing_count",
            )
        },
        source_levels_compared=False,
        output_levels_compared=False,
        panel_subdivision_refinement_checked=False,
    )
    return report


def compare_witnesses(previous: dict[str, Any], refined: dict[str, Any]) -> dict[str, object]:
    """Compare actual counts, not signed integrals or their digests as a proxy for L1."""
    for key in (
        "case",
        "shield_g_cm2",
        "input_and_output_nodes",
        "common_window_mev",
        "depth_steps",
        "survival_steps",
        "depth_policy",
        "source_xy_sha256",
        "output_edges_mev",
    ):
        if key not in previous or previous[key] != refined.get(key):
            raise ValueError(f"Witness settings differ or are absent: {key}")
    if (
        previous["source_xy_sha256"] != SOURCE_SHA256
        or previous["case"] != CASE
        or previous["shield_g_cm2"] != 1
        or tuple(previous["common_window_mev"]) != WINDOW
        or previous["input_and_output_nodes"] != 161
        or previous["depth_steps"] != 24
        or previous["survival_steps"] != 64
        or previous["depth_policy"] != "shared_legacy"
    ):
        raise ValueError("Witnesses are not the fixed LEO v4 calculation.")
    edges = previous["output_edges_mev"]
    if (
        len(edges) != 162
        or not all(type(v) in (float, int) and isfinite(v) and v > 0 for v in edges)
        or any(b <= a for a, b in zip(edges, edges[1:]))
        or edges[0] > WINDOW[0]
        or edges[-1] < WINDOW[1]
        or tuple(edges)
        != log_bin_edges_from_centers(
            refine_grid(DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON, 2)
        )
    ):
        raise ValueError("Invalid common output bin edges.")
    counts = []
    for witness, sub, n in ((previous, 1, 944), (refined, 2, 1884)):
        if (
            witness.get("incident_panel_subdivisions") != sub
            or witness.get("planned_vector_responses") != n
            or witness.get("panel_details", {}).get("response_evaluations") != n
            or witness.get("status") != "INCOMPLETE"
            or witness.get("normative_export_allowed") is not False
        ):
            raise ValueError("Incomplete computation or incompatible comparison order.")
        values = witness.get("panel_bin_counts_in_common_window_cm_minus2")
        if (
            not isinstance(values, (list, tuple))
            or len(values) != 161
            or not all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in values)
            or not isclose(fsum(values), witness["panel_integral_cm2"], rel_tol=1e-14)
        ):
            raise ValueError("Invalid or missing bin counts or integral.")
        counts.append(values)
    if not isclose(fsum(counts[0]), ORIGINAL_PANEL_1_INTEGRAL, rel_tol=2e-12):
        raise ValueError("Subdivision 1 no longer reproduces the original pilot.")
    first, second = map(fsum, counts)
    return {
        "case": previous["case"],
        "source_xy_sha256": SOURCE_SHA256,
        "counts_unit": "cm^-2",
        "normalization": "subdivision_1_integral_on_common_window",
        "panel1_cm_minus2": first,
        "panel2_cm_minus2": second,
        "signed_relative_to_panel1": (second - first) / first,
        "normalized_l1_relative_to_panel1": fsum(abs(b - a) for a, b in zip(*counts, strict=True))
        / first,
        "bins": len(counts[0]),
        "window_mev": WINDOW,
        "physical_accuracy_verified": False,
        "normative_export_allowed": False,
        "status": "INCOMPLETE",
        "zero_positive_transitions": sum(
            (a == 0) != (b == 0) for a, b in zip(*counts, strict=True)
        ),
    }


def read_witness(path: Path) -> tuple[dict[str, Any], str]:
    """Read the plain/gzip format of write_new_json_report; hash original bytes."""
    limit = 1024 * 1024  # Each fixed 161-bin witness fits easily in this budget.
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Stored witness exceeds its read budget.")
    if path.suffix.casefold() == ".gz":
        with gzip.GzipFile(fileobj=BytesIO(raw), mode="rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Decoded witness exceeds its read budget.")
    else:
        data = raw
    result: Any = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("A witness must be a JSON object.")
    return result, sha256(raw).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-only", action="store_true")
    parser.add_argument(
        "--panel-only", action="store_true", help="Do not repeat the legacy reference."
    )
    parser.add_argument("--subdivisions", choices=(1, 2), type=int, default=1)
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("PANEL1", "PANEL2"),
        help="Compare the two complete saved witnesses by output bin, without any transport.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output already exists.")
    if args.compare:
        if args.cost_only or args.panel_only or args.subdivisions != 1:
            parser.error("--compare takes two saved reports and no numerical options.")
        (a, sha_a), (b, sha_b) = (read_witness(p) for p in args.compare)
        report = compare_witnesses(a, b)
        report["witness_sha256"] = [sha_a, sha_b]
    else:
        report = run(
            cost_only=args.cost_only, subdivisions=args.subdivisions, panel_only=args.panel_only
        )
    if args.output:
        write_new_json_report(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))
