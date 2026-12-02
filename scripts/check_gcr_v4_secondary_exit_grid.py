"""V4 LEO proton secondaries: evaluate the 321-bin exit grid on the fixed 321-point source.

Both original exit grids are checked before transport; only the 321-bin
response is evaluated. The independent 161-bin witness is from commit 4821e52.
This opt-in experiment does not change model defaults or qualify nuclear data.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from typing import Any

from check_gcr_v4_proton_density import WINDOW, sources
from check_gcr_v4_secondary_pilot import CASE
from check_gcr_v4_secondary_source_grid import DIGESTS, LIMIT, window_counts
from radar.core.types import (
    AngularBasis,
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.shielding import proton_al_secondary as inner
from radar.shielding import proton_incident_panels as panels
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import load_normative_shielding_tables
from radar.validation.report_io import write_new_json_report


SOURCE_SHA256 = DIGESTS[1]
GL4_SHA256 = "e4ae6d4e92480bc95e22b1683447ef017c8e5241ba60ac0dc445138fba533cd7"
SOURCE_GRID_WITNESS_SHA256 = "f83a2d948c7c9895b928e7b8ea017061151ffd96f7f28bc54ae051d9fc838fc5"
EDGES_SHA256 = {
    161: "858e8d9342f4f6c03203578a95f856b73820d982563d1016740ce5281ca07c1d",
    321: "92af6052505400b9f30b8b6e103b028ce6b97c9b1e9ce9cdf519f3210222260e",
}


def _digest(obj: object) -> str:
    return sha256(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_runtime(diagnostics: dict[str, Any]) -> None:
    expected = {
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "physical_accuracy_verified": False,
        "implicit_time_factor_applied": False,
        "source_grid_remapped": False,
        "response_cache_scope": "one_invocation_fixed_tables_shield_output_and_depth_policy",
        "source_count": 1,
        "common_source_node_count": 321,
        "whole_source_nodes_retained_in_partition": True,
        "subdivisions": 1,
        "depth_partition_strategy": "shared_legacy",
        "depth_partition_budget_exceeded": True,
        "depth_output_crossing_count": 0,
        "response_evaluation_unit": "vector_exit_spectrum_response",
        "planned_response_evaluations": LIMIT,
        "response_evaluations": LIMIT,
        "primitive_response_evaluations": LIMIT,
        "response_bin_evaluations": LIMIT * 321,
        "scalar_bin_response_evaluations": 0,
        "panel_count": 621,
        "omitted_unsupported_intervals": 298,
    }
    for key, value in expected.items():
        actual = diagnostics.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Unmatched or incomplete exit-grid calculation: {key}: {actual!r}.")


def run(*, preflight: bool = False) -> dict[str, Any]:
    s = sources(4)["LEO", AssessmentMode.CUMULATIVE]
    if (
        s.location is not SpectrumLocation.ON_ORBIT
        or s.source is not RadiationSource.GCR
        or s.particle is not Particle.PROTON
        or s.axis_kind is not SpectrumAxisKind.KINETIC_ENERGY
        or s.model_reference is None
        or s.model_reference.version != OST_GCR_SOURCE_VERSION
        or s.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE
        or s.quantity is not SpectrumQuantity.DIFFERENTIAL_FLUENCE
        or s.y_unit is not Unit.DIFFERENTIAL_FLUENCE
        or s.x_unit is not Unit.MEV
        or s.angular_basis is not AngularBasis.OMNIDIRECTIONAL_4PI
        or s.assessment_mode is not AssessmentMode.CUMULATIVE
        or s.temporal_basis is not TemporalBasis.MISSION_TOTAL
        or s.mission_duration_s != 157788000.0
        or len(s.x) != 321
        or (s.x[0], s.x[-1]) != WINDOW
        or _digest((s.x, s.y)) != SOURCE_SHA256
    ):
        raise ValueError("Not the original 321-point LEO cumulative v4 proton source.")
    tables = load_normative_shielding_tables()
    stop, kernel = tables.proton_al_range, tables.secondary_proton_kernel
    if not kernel.products or kernel.nonelastic_cross_section is None:
        raise ValueError("Missing attenuation or production data.")
    options = panels.IncidentPanelQuadrature(
        subdivisions=1, max_response_evaluations=LIMIT, depth_partition_strategy="shared_legacy"
    )
    knots = inner._active_cell_incident_energy_knots(kernel=kernel, stopping_table=stop)
    boundaries = inner._point_source_quadrature_boundaries(
        source_nodes=s.x, incident_energy_knots=knots, stopping_table=stop, thickness_g_cm2=1.0
    )
    plan, _ = panels._prepare_panels((s,), boundaries, stop, kernel, 1.0, options)
    energies = sorted({e for p in plan for e, _, _ in p.samples})
    if len(energies) != LIMIT or _digest(energies) != GL4_SHA256:
        raise ValueError("Actual incident GL4 sample energies differ from the 161-bin preflight.")
    layout: dict[str, Any] = {}
    depth_options = inner.DepthCrossingQuadrature()
    for centers in (s.x[::2], s.x):
        size = len(centers)
        edges = log_bin_edges_from_centers(centers)
        depth = inner._prepare_exit_depth_partition(
            output_edges_mev=edges,
            thickness_g_cm2=1.0,
            stopping_table=stop,
            kernel=kernel,
            options=depth_options,
        )
        if _digest(edges) != EDGES_SHA256[size] or not depth.budget_exceeded or depth.knots_g_cm2:
            raise ValueError(f"The {size}-bin exit layout or inner depth policy changed.")
        layout[str(size)] = {
            "output_bins": size,
            "output_edges_sha256": _digest(edges),
            "planned_vector_responses": len(energies),
            "gl4_energy_sha256": _digest(energies),
            "response_bin_evaluations": size * len(energies),
            "depth_partition_budget_exceeded": depth.budget_exceeded,
            "depth_output_crossing_count": len(depth.knots_g_cm2),
        }
    edges = log_bin_edges_from_centers(s.x)
    report: dict[str, Any] = {
        "schema": "radar.gcr-v4-secondary-exit-grid.v1",
        "baseline_code": "4821e520dc241460594f9fe35ab99b4c9a720049",
        "case": CASE,
        "shield_g_cm2": 1.0,
        "common_window_mev": WINDOW,
        "depth_steps": 24,
        "survival_steps": 64,
        "depth_policy": "shared_legacy",
        "incident_panel_subdivisions": 1,
        "previous_161_witness_sha256": SOURCE_GRID_WITNESS_SHA256,
        "planned_vector_responses": LIMIT,
        "sources": {
            "fine_321": {
                "x_mev": s.x,
                "y_per_mev": s.y,
                "xy_sha256": SOURCE_SHA256,
                "y_unit": s.y_unit.value,
                "point_source_integral_cm_minus2": s.integral_conserved(),
                "model_version": s.model_reference.version,
                "mission_duration_s": s.mission_duration_s,
            }
        },
        "output_centers_mev": s.x,
        "output_edges_mev": edges,
        "preflight_by_output": layout,
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "physical_accuracy_verified": False,
    }
    if preflight:
        return {**report, "transport_evaluated": False}
    result = panels.calculate_secondary_panel_spectra(
        sources=(s,),
        output_energy_centers_mev=s.x,
        thickness_g_cm2=1.0,
        stopping_table=stop,
        kernel=kernel,
        options=options,
        depth_steps=24,
        survival_integration_steps=64,
        depth_quadrature=depth_options,
    )
    validate_runtime(result.diagnostics)
    (out,) = result.spectra
    if (
        out.x != s.x
        or out.axis_kind is not s.axis_kind
        or out.model_reference is None
        or out.model_reference.version != s.model_reference.version
        or out.bin_edges != edges
        or out.source is not s.source
        or out.particle is not s.particle
        or out.x_unit is not s.x_unit
        or out.y_unit is not s.y_unit
        or out.quantity is not s.quantity
        or out.angular_basis is not s.angular_basis
        or out.temporal_basis is not s.temporal_basis
        or out.assessment_mode is not s.assessment_mode
        or out.mission_duration_s != s.mission_duration_s
        or out.location is not SpectrumLocation.BEHIND_SHIELD
        or out.shielding is None
        or (out.shielding.material, out.shielding.areal_density_g_cm2) != ("aluminium", 1.0)
        or out.ordinate_basis is not SpectrumOrdinateBasis.BIN_AVERAGE
        or not out.incomplete_reasons
        or out.completeness is not SpectrumCompleteness.INCOMPLETE
    ):
        raise ValueError("Wrong provenance or units for the 321-bin secondary spectrum.")
    counts = window_counts(out.y, edges, WINDOW)
    return {
        **report,
        "transport_evaluated": True,
        "diagnostics": result.diagnostics,
        "outputs": {
            "fine_321": {
                "ordinate_per_mev": out.y,
                "counts_cm_minus2": counts,
                "integral_cm_minus2": fsum(counts),
                "unit": out.y_unit.value,
                "incomplete_reasons": out.incomplete_reasons,
            }
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="No secondary transport.")
    parser.add_argument("--output", type=Path, help="New .json or .json.gz witness.")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output already exists.")
    report = run(preflight=args.preflight)
    if args.output:
        write_new_json_report(args.output, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("planned_vector_responses", "transport_evaluated", "preflight_by_output")
            },
            indent=2,
            allow_nan=False,
        )
    )
