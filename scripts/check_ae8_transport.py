"""Trace AE8/AP8 sampling deltas through Al. Diagnostic only; no model switching."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from typing import Any

from radar.core.profiles import ERB_PROJECT_PROFILES
from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode, Particle
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel
from radar.erb.model import ErbModelInput
from radar.erb.shielding import (
    calculate_erb_electron_shielding_spectrum as electrons,
    calculate_erb_proton_shielding_spectrum as protons,
)
from radar.pipelines.execution import build_pipeline_source_models
from radar.shielding.output_grid import extend_low_edges
from radar.shielding.proton_al_secondary import calculate_secondary_proton_spectrum_through_al
from radar.shielding.proton_windows import native_exit_window
from radar.shielding.resources import (
    ShieldingNormativeTables, load_normative_shielding_tables, proton_table_identity,
)
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import build_stage4_reference_config
from scripts.check_erb_sampling import KINDS, SCENARIOS, compare

PROFILE = ERB_PROJECT_PROFILES["AE8/AP8"]
Record = dict[str, Any]
Matrix = tuple[tuple[float, ...], ...]


def _response(spectrum: Spectrum1D, depth: float, tables: ShieldingNormativeTables) -> Matrix:
    """Only the fixed-bin single-generation term is linear in bin intensity."""
    if not spectrum.bin_edges:
        raise ValueError("Expected native RADBELT bins.")
    window = native_exit_window(spectrum.x, spectrum.bin_edges)
    columns = []
    for i in range(len(spectrum.x)):
        unit = tuple(float(i == j) for j in range(len(spectrum.x)))
        response = calculate_secondary_proton_spectrum_through_al(
            incident_spectrum=replace(spectrum, y=unit), stopping_table=tables.proton_al_range,
            kernel=tables.secondary_proton_kernel, thickness_g_cm2=depth,
            output_energy_centers_mev=window.centers, output_bin_edges_mev=window.edges,
        )
        if response.bin_edges != window.edges or response.x != window.centers:
            raise ValueError("Secondary grid changed.")
        columns.append(response.y)
    return tuple(zip(*columns, strict=True))


def _fold(spectrum: Spectrum1D, matrix: Matrix) -> tuple[float, ...]:
    return tuple(fsum(x * a for x, a in zip(spectrum.y, row, strict=True)) for row in matrix)


def _verified_response(
    anchor: Spectrum1D, depth: float, tables: ShieldingNormativeTables,
) -> tuple[Matrix, int]:
    matrix = _response(anchor, depth, tables)
    direct = protons(spectrum=anchor, tables=tables, thickness_g_cm2=depth)
    if not all(isclose(a, b, rel_tol=1e-10, abs_tol=0.) for a, b in zip(
        direct.secondary.y, _fold(anchor, matrix), strict=True,
    )):
        raise ValueError("Secondary response differs from the direct operator.")
    return matrix, sum(y > 0 for y in direct.secondary.y)


def _behind(
    s: Spectrum1D, depth: float, tables: ShieldingNormativeTables, matrix: Matrix,
) -> Spectrum1D:
    if s.particle is Particle.ELECTRON:
        out = electrons(spectrum=s, tables=tables, thickness_g_cm2=depth).primary
    elif depth == 0:
        out = protons(spectrum=s, tables=tables, thickness_g_cm2=0).total
    else:
        # Primary reconstruction must run on each actual input, not a basis.
        primary = protons(spectrum=s, tables=tables, thickness_g_cm2=depth,
                          include_secondary_protons=False).primary_survived
        out = replace(primary, y=tuple(a + b for a, b in zip(
            primary.y, _fold(s, matrix), strict=True,
        )))
    expected = extend_low_edges(s.bin_edges) if depth and s.bin_edges else s.bin_edges
    if (out.x[-len(s.x):] != s.x or out.bin_edges != expected or out.y_unit != s.y_unit
            or out.mission_duration_s != s.mission_duration_s or out.assessment_mode != s.assessment_mode
            or (not depth and out.y != s.y)):
        raise ValueError("Grid, temporal contract or zero-shield identity changed.")
    return out


def _inputs(paths: list[Path], templates: dict[str, Spectrum1D], version: str) -> Record:
    cases: Record = {}
    for path in paths:
        raw = path.read_bytes()
        source = json.loads(raw)
        if source["schema"] != "radar.stage4.engineering_erb_sampling.v1":
            raise ValueError("Expected an engineering orbit-grid report.")
        for name, case in source["cases"].items():
            key = f"{name}:{sha256(raw).hexdigest()}"
            if name not in SCENARIOS:
                raise ValueError("Unknown Stage-4 orbit.")
            cfg = build_stage4_reference_config(SCENARIOS[name], AssessmentMode.PEAK, profile=PROFILE)
            if (case["profile"] != PROFILE.value or case["version"] != version
                    or case["mission"] != asdict(cfg.mission) or case["orbit"] != asdict(cfg.orbit)
                    or case["kp"] != cfg.kp
                    or set(case["runs"]) != {"base", "double"} or key in cases):
                raise ValueError("Expected one native AE8/AP8 grid pair per case.")
            base, fine = (case["runs"][level]["metadata"] for level in ("base", "double"))
            for field in ("radbelt_anomaly_grid", "radbelt_sampling_policy",
                          "radbelt_mean_weighting", "radbelt_peak_rounds"):
                if base.get(field) != fine.get(field):
                    raise ValueError(f"Different sampling policies: {field}.")
            for axis in ("anomaly_samples", "node_samples"):
                if int(base[axis]) <= 0 or int(fine[axis]) != 2 * int(base[axis]):
                    raise ValueError("Both dimensions must double.")
            for run in case["runs"].values():
                if run["spectra"].keys() != templates.keys():
                    raise ValueError("Missing or unexpected spectrum.")
                for label, s in templates.items():
                    data = run["spectra"][label]
                    sampling = data.get("sampling", {})
                    original = case["runs"]["base"]["spectra"][label].get("sampling", {})
                    if sampling.get("radbelt_peak_rule") != original.get("radbelt_peak_rule"):
                        raise ValueError("Different peak searches.")
                    if (not s.bin_edges or list(s.x) != data["x"] or list(s.bin_edges) != data["edges"]
                            or s.y_unit.value != data["unit"] or len(data["y"]) != len(s.x)):
                        raise ValueError("Unexpected grid or units.")
            cases[key] = case
    if not cases:
        raise ValueError("Empty sampling report.")
    return cases


def _templates() -> tuple[dict[str, Spectrum1D], str]:
    cfg = build_stage4_reference_config(SCENARIOS["LEO"], AssessmentMode.PEAK, profile=PROFILE)
    original = build_pipeline_source_models(cfg).erb_model
    if not isinstance(original, McIlwainAe8Ap8ErbModel):
        raise ValueError("Expected the original McIlwain AE8/AP8 model.")
    model = replace(original, anomaly_samples=1, node_samples=1, peak_rounds=0)
    # Templates supply only the common native bin grid and mode contract. The
    # incident intensities and coverage always come from the supplied reports.
    templates = {f"{p.spectrum.particle.value} {p.kind.value}": p.spectrum
                 for p in model.calculate(ErbModelInput(cfg)).products if p.kind in KINDS}
    return templates, model.metadata.version


def low_l_transport(report: Record) -> Record:
    """Transport all low-L hypotheses on an identical AP8 grid, without changing production."""
    templates, version = _templates()
    cfg = build_stage4_reference_config(SCENARIOS["LEO"], AssessmentMode.PEAK, profile=PROFILE)
    orbit = report["orbit"]
    if (report["schema"] != "radar.stage4.ap8_low_l.v1"
            or orbit["parameters"] != asdict(cfg.orbit) or orbit["mission"] != asdict(cfg.mission)):
        raise ValueError("Expected the low-L reference mission.")
    incident: dict[str, dict[str, Spectrum1D]] = {}
    for label in ("proton maximum_flux", "proton mission_fluence"):
        s = templates[label]
        data = orbit["spectra"][label]
        if (tuple(data["edges"]) != s.bin_edges or data["unit"] != s.y_unit.value
                or s.mission_duration_s not in (None, orbit["seconds"])):
            raise ValueError("Incompatible low-L spectrum.")
        incident[label] = {k: replace(s, y=tuple(data[k])) for k in (
            "ap8", "substituted", "substituted_power", "substituted_regular",
        )}
    anchor = incident["proton maximum_flux"]["ap8"]
    tables = load_normative_shielding_tables(include_hze=False)
    layers: Record = {}
    for depth in (0., *cfg.shielding.thicknesses_g_cm2):
        matrix, count = _verified_response(anchor, depth, tables) if depth else ((), 0)
        if depth and not count:
            raise ValueError("Secondary verification spectrum is empty.")
        layer: Record = {"verified_secondary_bins": count}
        for label, inputs in incident.items():
            outputs = {k: _behind(s, depth, tables, matrix) for k, s in inputs.items()}
            layer[label] = {k: dict(integral=s.integral_conserved(), y=s.y)
                            for k, s in outputs.items()}
        layers[f"{depth:g}"] = layer
    return dict(model=version, proton_tables=proton_table_identity(), layers=layers,
                status="INCOMPLETE", normative_export_allowed=False)


def run(paths: list[Path]) -> Record:
    templates, version = _templates()
    cfg = build_stage4_reference_config(SCENARIOS["LEO"], AssessmentMode.PEAK, profile=PROFILE)
    cases = _inputs(paths, templates, version)
    tables = load_normative_shielding_tables(include_hze=False)
    # A one-point grid can miss the belt completely. Check linearity against
    # an actual nonempty incident spectrum, not the template's intensities.
    peak = "proton maximum_flux"
    anchor_case, anchor_level, anchor = max(
        ((key, level, replace(templates[peak], y=tuple(grid["spectra"][peak]["y"])))
         for key, case in cases.items() for level, grid in case["runs"].items()),
        key=lambda item: item[2].integral_conserved(),
    )
    if not any(anchor.y):
        raise ValueError("Need a nonzero proton peak to verify secondary transport.")
    results: Record = {key: {} for key in cases}
    positive_secondary_bins = {}
    for depth in (0., *cfg.shielding.thicknesses_g_cm2):
        matrix, count = _verified_response(anchor, depth, tables) if depth else ((), 0)
        if depth:
            positive_secondary_bins[f"{depth:g}"] = count
        for key, case in cases.items():
            layers = {}
            for label, template in templates.items():
                pair = []
                for level in ("base", "double"):
                    data = case["runs"][level]["spectra"][label]
                    s = replace(template, y=tuple(data["y"]))
                    out = _behind(s, depth, tables, matrix)
                    regular = data.get("sampling", {}).get("radbelt_map_support") == "regular"
                    pair.append(dict(x=out.x, y=out.y, unit=out.y_unit.value,
                                     support_complete=data["support_complete"] and regular,
                                     integral=out.integral_conserved()))
                delta = compare(*pair)
                if pair[0]["integral"] == pair[1]["integral"] == 0:
                    delta["below_one_percent"] = None
                layers[label] = dict(base=pair[0]["integral"], double=pair[1]["integral"], **delta)
            results[key][f"{depth:g}"] = layers
        print(f"Al {depth:g} done", flush=True)
    return dict(schema="radar.stage4.ae8_al_sampling.v1", profile=PROFILE.value,
                model=version, proton_tables=proton_table_identity(),
                direct_check=dict(case=anchor_case, run=anchor_level, product=peak,
                                  positive_secondary_bins=positive_secondary_bins),
                status="INCOMPLETE", normative_export_allowed=False,
                scope="Grid sensitivity only. Known contributions, no physical qualification.",
                cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path.")
    write_new_json_report(args.output, run(args.reports))
