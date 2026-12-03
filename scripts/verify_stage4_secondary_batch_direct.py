"""Independently replay ordinary rows or the GEO ERB onset with public GL4."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
from typing import Any

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.core.spectra import Spectrum1D
from radar.shielding.proton_al_secondary import calculate_secondary_proton_spectrum_through_al
from radar.shielding.proton_incident_panels import calculate_secondary_panel_spectra
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from radar.validation.report_io import write_new_json_report
from stage4_secondary_batch_inputs import Matrix, levels
from stage4_secondary_batch_operator import digest

CASES = (
    (2, "LEO", "gcr", "cumulative", 0.1),
    (4, "GEO", "sep", "peak", 0.01),
    (4, "HEO", "erb", "cumulative", 3.0),
)
Case = tuple[int, str, str, str, float]


def direct(case_and_source: tuple[Case, Spectrum1D]) -> dict[str, Any]:
    case, s = case_and_source
    out = calculate_secondary_proton_spectrum_through_al(
        incident_spectrum=s,
        stopping_table=load_normative_proton_al_range_table(),
        kernel=load_normative_secondary_proton_kernel(),
        output_energy_centers_mev=OUT,
        thickness_g_cm2=case[-1],
        depth_steps=24,
        survival_integration_steps=64,
    )
    if (
        not out.bin_edges
        or out.x != OUT
        or out.y_unit != s.y_unit
        or out.completeness != "incomplete"
    ):
        raise ValueError("Unexpected ordinary spectral output.")
    return {
        "case": case,
        "xy_sha256": digest((s.x, s.y)),
        "edges_mev": out.bin_edges,
        "unit": out.y_unit.value,
        "density_per_mev": out.y,
        "incomplete_reasons": out.incomplete_reasons,
    }


def direct_panel_geo(data: dict[int, Matrix]) -> list[dict[str, Any]]:
    """Keep both true input functions; a zero-valued partition guide fixes only the mesh."""
    modes = ("peak", "cumulative")
    actual = tuple(data[4]["GEO", "erb", mode] for mode in modes)
    lo, hi = actual[0].x[0], actual[0].x[-1]
    nodes = tuple(
        sorted(
            {
                e
                for matrix in data.values()
                for src in matrix.values()
                for e in src.x
                if lo <= e <= hi
            }
        )
    )
    guide = replace(actual[0], x=nodes, y=(0.0,) * len(nodes), model="zero_partition_guide")
    result = calculate_secondary_panel_spectra(
        sources=(*actual, guide),
        stopping_table=load_normative_proton_al_range_table(),
        kernel=load_normative_secondary_proton_kernel(),
        output_energy_centers_mev=OUT,
        thickness_g_cm2=0.01,
        depth_steps=24,
        survival_integration_steps=64,
    )
    if any(result.spectra[-1].y):
        raise ValueError("An identically zero partition guide changed the source measure.")
    rows = []
    for mode, s, out in zip(modes, actual, result.spectra[:2], strict=True):
        if not out.bin_edges or out.x != OUT or out.y_unit != s.y_unit or not any(out.y):
            raise ValueError("Expected a nonzero, bin-resolved GEO ERB onset.")
        rows.append(
            {
                "case": (4, "GEO", "erb", mode, 0.01),
                "xy_sha256": digest((s.x, s.y)),
                "edges_mev": out.bin_edges,
                "unit": out.y_unit.value,
                "density_per_mev": out.y,
                "incomplete_reasons": out.incomplete_reasons,
                "cached_responses": result.diagnostics["response_evaluations"],
                "guide_nodes": len(nodes),
                "guide_measure": 0.0,
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--matrix", type=Path, help="Full .json.gz batch; absent for direct-only run")
    p.add_argument("--matrix-sha", help="Required when checking the calculated matrix")
    p.add_argument(
        "--panel-geo", action="store_true", help="Verify the nonzero GEO 0.01 GL4 onset."
    )
    args = p.parse_args()
    if args.output.exists() or bool(args.matrix) != bool(args.matrix_sha):
        raise ValueError("Choose a new report path and supply both matrix arguments or neither.")
    data = levels()
    if args.panel_geo:
        rows = direct_panel_geo(data)
    else:
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(direct, [(c, data[c[0]][c[1], c[2], c[3]]) for c in CASES]))
    mismatches = []
    if args.matrix:
        raw = args.matrix.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.matrix_sha:
            raise ValueError("Matrix hash mismatch.")
        batch = json.loads(gzip.decompress(raw))
        expected = "secondary_common_gl4_batch" if args.panel_geo else "secondary_centre_batch"
        if (
            batch["schema"] != f"radar.stage4.{expected}.v1"
            or batch["preflight"] is not False
            or len(batch["comparisons"]) != 108
        ):
            raise ValueError("Not a finished matrix.")
        index = {
            (r["level"], r["orbit"], r["source"], r["mode"], r["shield_g_cm2"]): r
            for j in batch["jobs"]
            for r in j["rows"]
        }
        for r in rows:
            b = index[r["case"]]
            if (
                r["xy_sha256"] != b["xy_sha256"]
                or list(r["edges_mev"]) != b["edges_mev"]
                or r["unit"] != b["incident_unit"]
            ):
                raise ValueError("Mismatched orbital source, output grid or units.")
            if any(
                not isclose(x, y, rel_tol=2e-11, abs_tol=0.0)
                for x, y in zip(r["density_per_mev"], b["density_per_mev"], strict=True)
            ):
                raise ValueError("Unfactored transport differs in a bin.")
            mismatches.append(
                max(
                    (
                        abs(x / y - 1)
                        for x, y in zip(r["density_per_mev"], b["density_per_mev"], strict=True)
                        if y
                    ),
                    default=0.0,
                )
            )
    write_new_json_report(
        args.output,
        {
            "scope": (
                "public common-panel GL4 GEO ERB at 0.01; original functions, zero partition guide"
                if args.panel_geo
                else "unfactored centre-times-width historical whole-bin MT3"
            ),
            "physical_accuracy_verified": False,
            "normative_export_allowed": False,
            "direct": rows,
            "matrix_sha": args.matrix_sha,
            "maximum_relative_differences": mismatches,
        },
    )


if __name__ == "__main__":
    main()
