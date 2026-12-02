"""V4 LEO proton secondary fluence: change incident nodes, not output bins or quadrature.

The linear control represents the same piecewise-linear function with redundant
nodes. All three sources share a *single* vector-response cache on the union of
their nodes. Unsupported reaction intervals do not acquire a zero physical yield.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import replace
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Any

from check_gcr_v4_proton_density import WINDOW, sources
from check_gcr_v4_secondary_pilot import CASE, SOURCE_SHA256
from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode, SpectrumCompleteness, SpectrumOrdinateBasis
from radar.shielding import proton_al_secondary as inner
from radar.shielding import proton_incident_panels as panels
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import load_normative_shielding_tables
from radar.validation.report_io import write_new_json_report

NAMES = ("coarse_161", "fine_321", "coarse_linear_on_321")
DIGESTS = (
    SOURCE_SHA256,
    "914dad1e016532fd7af5c2642d1381ab92676aedf9c485273aca164fcfc7ba8b",
    "d2db002bdc5c4c48cefcd189edafb0cf666773667e49d3356a0a7b883d08522d",
)
LIMIT = 1212


def _finite(v: float) -> bool:
    return type(v) in (float, int) and isfinite(v)


def _axis(xs: tuple[float, ...]) -> bool:
    return (
        len(xs) >= 2
        and all(_finite(e) and e > 0 for e in xs)
        and all(b > a for a, b in zip(xs, xs[1:]))
    )


def linear_resample(coarse: Spectrum1D, grid: tuple[float, ...]) -> Spectrum1D:
    """Insert redundant nodes into the same function; never omit a source kink."""
    if (
        coarse.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE
        or not _axis(grid)
        or grid[0] != coarse.x[0]
        or grid[-1] != coarse.x[-1]
        or not set(coarse.x) <= set(grid)
    ):
        raise ValueError("The refinement must retain all original point nodes and both endpoints.")
    values = []
    for e in grid:
        j = bisect_right(coarse.x, e) - 1
        if e == coarse.x[j]:
            values.append(coarse.y[j])
        else:
            w = (e - coarse.x[j]) / (coarse.x[j + 1] - coarse.x[j])
            values.append((1 - w) * coarse.y[j] + w * coarse.y[j + 1])
    return replace(coarse, x=grid, y=tuple(values))


def window_counts(
    ordinates: tuple[float, ...],
    edges: tuple[float, ...],
    window: tuple[float, float],
) -> tuple[float, ...]:
    """Bin averages times exact overlap widths; no interpolation of histograms."""
    if (
        not _axis(edges)
        or len(ordinates) + 1 != len(edges)
        or not _axis(window)
        or len(window) != 2
        or not edges[0] <= window[0] < window[1] <= edges[-1]
        or not all(_finite(y) and y >= 0 for y in ordinates)
    ):
        raise ValueError("Invalid counts grid, spectral density or uncovered output window.")
    return tuple(
        y * max(0.0, min(b, window[1]) - max(a, window[0]))
        for y, a, b in zip(ordinates, edges[:-1], edges[1:], strict=True)
    )


def compare_counts(reference: tuple[float, ...], candidate: tuple[float, ...]) -> dict[str, Any]:
    if (
        not reference
        or len(reference) != len(candidate)
        or any(not _finite(n) or n < 0 for seq in (reference, candidate) for n in seq)
    ):
        raise ValueError(
            "Counts must be nonempty equal-length sequences of finite nonnegative numbers."
        )
    a, b = fsum(reference), fsum(candidate)
    pairs = tuple(zip(reference, candidate, strict=True))
    return {
        "reference_integral": a,
        "candidate_integral": b,
        "signed_relative_to_reference": (b - a) / a if a else None,
        "normalized_l1_relative_to_reference": fsum(abs(y - x) for x, y in pairs) / a
        if a
        else None,
        "both_zero": sum(x == y == 0 for x, y in pairs),
        "both_positive": sum(x > 0 and y > 0 for x, y in pairs),
        "positive_to_zero": sum(x > 0 and y == 0 for x, y in pairs),
        "zero_to_positive": sum(x == 0 and y > 0 for x, y in pairs),
    }


def validate_batch(diagnostics: dict[str, Any], expected_responses: int) -> None:
    expected = {
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "physical_accuracy_verified": False,
        "implicit_time_factor_applied": False,
        "source_grid_remapped": False,
        "subdivisions": 1,
        "source_count": 3,
        "common_source_node_count": 321,
        "depth_partition_strategy": "shared_legacy",
        "whole_source_nodes_retained_in_partition": True,
        "response_evaluation_unit": "vector_exit_spectrum_response",
        "response_cache_scope": "one_invocation_fixed_tables_shield_output_and_depth_policy",
        "planned_response_evaluations": expected_responses,
        "response_evaluations": expected_responses,
        "primitive_response_evaluations": expected_responses,
    }
    if type(expected_responses) is not int or expected_responses < 1:
        raise ValueError("Expected vector-response count must be a positive integer.")
    for key, wanted in expected.items():
        got = diagnostics.get(key)
        if type(got) is not type(wanted) or got != wanted:
            raise ValueError(f"Unexpected batch diagnostics: {key}: {got!r} (expected {wanted!r}).")


def run(*, preflight: bool = False) -> dict[str, Any]:
    coarse, fine = (sources(factor)["LEO", AssessmentMode.CUMULATIVE] for factor in (2, 4))
    if (
        len(coarse.x) != 161
        or len(fine.x) != 321
        or fine.x[::2] != coarse.x
        or (coarse.x[0], coarse.x[-1]) != WINDOW
    ):
        raise ValueError("Not the nested, pinned finite-domain grids.")
    batch = (coarse, fine, linear_resample(coarse, fine.x))
    records: dict[str, Any] = {}
    for name, s, wanted in zip(NAMES, batch, DIGESTS, strict=True):
        digest = sha256(json.dumps((s.x, s.y), separators=(",", ":")).encode()).hexdigest()
        if digest != wanted:
            raise ValueError(f"Source coordinates or ordinates changed: {name}.")
        records[name] = {
            "x_mev": s.x,
            "y_per_mev": s.y,
            "xy_sha256": digest,
            "y_unit": s.y_unit.value,
            "point_source_integral_cm_minus2": s.integral_conserved(),
            "mission_duration_s": s.mission_duration_s,
            "representation": "linear_coarse_control" if name == NAMES[-1] else "orbital_model",
        }
    tables = load_normative_shielding_tables()
    stop, kernel = tables.proton_al_range, tables.secondary_proton_kernel
    if kernel.nonelastic_cross_section is None or not kernel.products:
        raise ValueError("Missing attenuation/production tables.")
    options = panels.IncidentPanelQuadrature(
        subdivisions=1, max_response_evaluations=LIMIT, depth_partition_strategy="shared_legacy"
    )
    knots = inner._active_cell_incident_energy_knots(kernel=kernel, stopping_table=stop)
    boundaries = inner._point_source_quadrature_boundaries(
        source_nodes=fine.x, incident_energy_knots=knots, stopping_table=stop, thickness_g_cm2=1.0
    )
    plan, _ = panels._prepare_panels(batch, boundaries, stop, kernel, 1.0, options)
    n = len({e for p in plan for e, _, _ in p.samples})
    if n != LIMIT:
        raise ValueError(f"Unexpected cost {n} instead of {LIMIT}; no transport run.")
    common = tuple(zip(coarse.y, fine.y[::2], strict=True))
    edges = log_bin_edges_from_centers(coarse.x)
    report: dict[str, Any] = {
        "schema": "radar.gcr-v4-secondary-source-grid.v1",
        "baseline_code": "7d905a5",
        "case": CASE,
        "shield_g_cm2": 1.0,
        "common_window_mev": WINDOW,
        "depth_steps": 24,
        "survival_steps": 64,
        "incident_panel_subdivisions": 1,
        "depth_policy": "shared_legacy",
        "planned_vector_responses": n,
        "source_order": NAMES,
        "sources": records,
        "shared_nodes": {
            "count": len(common),
            "unequal_ordinates": sum(a != b for a, b in common),
            "max_abs_difference": max(abs(a - b) for a, b in common),
            "max_relative_to_positive_coarse": max(abs(a - b) / a for a, b in common if a),
        },
        "output_centers_mev": coarse.x,
        "output_edges_mev": edges,
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "physical_accuracy_verified": False,
    }
    if preflight:
        return {**report, "transport_evaluated": False}
    result = panels.calculate_secondary_panel_spectra(
        sources=batch,
        output_energy_centers_mev=coarse.x,
        thickness_g_cm2=1.0,
        stopping_table=stop,
        kernel=kernel,
        options=options,
        depth_steps=24,
        survival_integration_steps=64,
    )
    validate_batch(result.diagnostics, n)
    outputs: dict[str, Any] = {}
    for name, s, out in zip(NAMES, batch, result.spectra, strict=True):
        if (
            out.x != coarse.x
            or out.bin_edges != edges
            or out.y_unit is not s.y_unit
            or out.assessment_mode is not AssessmentMode.CUMULATIVE
            or out.mission_duration_s != s.mission_duration_s
            or out.ordinate_basis is not SpectrumOrdinateBasis.BIN_AVERAGE
            or out.completeness is not SpectrumCompleteness.INCOMPLETE
        ):
            raise ValueError(f"Unexpected secondary product: {name}.")
        counts = window_counts(out.y, edges, WINDOW)
        outputs[name] = {
            "ordinate_per_mev": out.y,
            "counts_cm_minus2": counts,
            "integral_cm_minus2": fsum(counts),
            "unit": out.y_unit.value,
            "incomplete_reasons": out.incomplete_reasons,
        }
    first, second, check = (outputs[k]["counts_cm_minus2"] for k in NAMES)
    ctrl = compare_counts(first, check)
    if fsum(first) <= 0 or any(
        not isclose(a, b, rel_tol=5e-14, abs_tol=0.0) for a, b in zip(first, check, strict=True)
    ):
        raise ValueError("Inserting redundant linear source nodes changed the shared response.")
    return {
        **report,
        "transport_evaluated": True,
        "outputs": outputs,
        "diagnostics": result.diagnostics,
        "comparisons": {
            "fine_vs_coarse": compare_counts(first, second),
            "linear_control_vs_coarse": ctrl,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight", action="store_true", help="Prepare actual panels, skip all transport."
    )
    parser.add_argument("--output", type=Path, help="New .json or .json.gz witness.")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output already exists.")
    report = run(preflight=args.preflight)
    if args.output is not None:
        write_new_json_report(args.output, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("planned_vector_responses", "transport_evaluated", "comparisons")
                if k in report
            },
            indent=2,
            allow_nan=False,
        )
    )
