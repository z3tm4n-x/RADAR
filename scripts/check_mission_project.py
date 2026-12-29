"""Audit saved mission projects against the pinned Stage 4.3/4.5 numerical inputs."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Any

from radar.core.profiles import MethodologyProfile
from radar.core.spectra import Spectrum1D
from radar.core.units import Unit
from radar.erb.irene_replay import _APPROVED_SHA256
from radar.project_io import read_project_file
from radar.report_io import write_new_json_report
from radar.shielding.mission_grids import proton_windows
from radar.shielding.resources import load_normative_shielding_tables
from radar.spectral_coverage import COVERAGE_TABLE_ID, spectral_coverage_table
from radar.validation import proton_grid_sources as saved
from radar.validation.source_grid_matrix import _pins
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS,
    build_stage4_reference_config,
)
from scripts import check_stage45_identity as control
from scripts.check_local_mission import local_for
from scripts.check_mission_gl4 import ARCHIVE_MATRIX

CHECKS = "767b0a8890fc2e879bf46de41c9c1b2254ac1251d51c83177e6c9685a3ad8669"
GL4 = "77e6843eadbb4c5914f1402519e17a77f10f9d98e0cdd033245fb7d970753e56"
Grid = tuple[float, ...]
Curve = tuple[Grid, Grid]
Row = dict[str, Any]
References = tuple[
    dict[tuple[str, str, str, float], Row],
    dict[tuple[str, str, str, int], Spectrum1D],
    dict[tuple[str, str, str, float], float],
    dict[control.Key, Spectrum1D],
]


def number(value: object) -> float:
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"Non-numeric spectral value: {value!r}")
    return float(value)


def compare(actual: float, expected: float, label: str) -> float:
    if (
        min(actual, expected) < 0
        or not isfinite(actual)
        or not isfinite(expected)
        or not isclose(actual, expected, rel_tol=2e-11)
    ):
        raise ValueError(f"{label}: {actual} vs {expected}")
    return abs(actual - expected) / expected if expected else 0.0


def check_sum(
    total: Curve, inputs: list[Curve], *, require_union: bool = False,
) -> dict[str, int | float | None]:
    """Compare counts by interval overlap. Two zero counts have no relative error."""
    edges, y = total
    if require_union:
        # Item 9 convergence is evaluated on these exact intervals. An equal
        # number of bins and an equal integral do not identify their edges.
        knots = {x for axis, _ in inputs for x in axis}
        if edges != tuple(sorted(knots)):
            raise ValueError("Wrong proton sum edges on the union of source windows.")
        if any(not any(e[0] <= a and b <= e[-1] for e, _ in inputs)
               for a, b in zip(edges, edges[1:])):
            raise ValueError("Gap in proton support.")
        compare(
            fsum(v * (b - a) for a, b, v in zip(edges[:-1], edges[1:], y, strict=True)),
            fsum(v * (b - a) for e, values in inputs
                 for a, b, v in zip(e[:-1], e[1:], values, strict=True)),
            "proton integral",
        )
    elif edges[0] != max(e[0] for e, _ in inputs) or edges[-1] != min(e[-1] for e, _ in inputs):
        raise ValueError("Wrong common support.")
    both_zero = 0
    errors = []
    for a, b, v in zip(edges[:-1], edges[1:], y, strict=True):
        expected = fsum(
            z * max(0.0, min(b, right) - max(a, left))
            for e, values in inputs
            for left, right, z in zip(e[:-1], e[1:], values, strict=True)
        )
        actual = v * (b - a)
        if actual == expected == 0:
            both_zero += 1
        else:
            errors.append(compare(actual, expected, "sum"))
    return dict(
        sum_positive_bins=len(errors),
        sum_both_zero_bins=both_zero,
        sum_max_relative=max(errors, default=None),
    )


def references(
    folder: Path, *, local_checks: Path | None = None, checks_sha256: str = CHECKS,
) -> References:
    """Select a complete source + transport pair; never mix a new grid with 4.5 totals."""
    data = (local_checks or folder / "s45_all_checks.json").read_bytes()
    if sha256(data).hexdigest() != checks_sha256:
        raise ValueError("Wrong direct GL4 control.")
    report = json.loads(data)
    if local_checks is not None:
        from scripts.stage4_secondary_batch_operator import digest
        from scripts.stage45_sources import load_rows

        if (report["schema"] != "radar.stage45.all_sources_checks.v1"
                or report["source_digest"] != digest(load_rows(folder.parent))
                or report["normative_export_allowed"] is not False
                or report["physical_accuracy_verified"] is not False
                or report["status"] != "INCOMPLETE"
                or report["zero_secondary_checks"] != 36
                or len(report["comparisons"]) != 780
                or report["time_factor"] != "none" or len(report["combined"]) != 720):
            raise ValueError("Direct controls do not match current mission sources.")
    totals = {
        (r["orbit"], r["mode"], r["source"], r["shield_g_cm2"]): r
        for r in report["combined"]
        if r["run"] == "base" and r["level"] == (2 if r["source"] in ("sep", "gcr") else 1)
    }
    if len(totals) != 120:
        raise ValueError("Expected 120 base proton spectra.")
    archive = saved._read_report(
        folder / (control.MATRIX_FILE if local_checks else "s45_v3_guards.json.gz"),
        control.MATRIX if local_checks else ARCHIVE_MATRIX,
        saved.MAX_COMPRESSED_BYTES,
        saved.MAX_DECODED_BYTES,
    )
    sources, let = {}, {}
    for sc in archive["scenarios"]:
        (level,) = (v for v in sc["levels"] if v["level"] == 2)
        for r in level["on_orbit_sources"]:
            source, mode, z = r["key"].split(":")
            sources[sc["scenario"], mode, source, int(z)] = saved.spectrum_from_json(
                r["product"]["spectrum"]
            )
        for r in level["hze_aggregates"]:
            let[sc["scenario"], r["mode"], r["source"], r["shield_g_cm2"]] = r["values"][
                "mapped_let_integral"
            ]
    return totals, sources, let, control._belts()


def audit(path: Path, refs: References, tables: Any, *, gl4: str = GL4) -> Row:
    project = read_project_file(path)
    config, result = project.calculation_config, project.calculation_result
    if not result or result.is_release_ready() or result.has_errors():
        raise ValueError("Missing result or unexpected normative permission.")
    profile = config.methodology.profile
    model = {
        MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN: "8",
        MethodologyProfile.OST_WITH_IRENE_ERB: "9",
    }[profile]
    (orbit,) = (o for o in STAGE4_REFERENCE_SCENARIOS if o.orbit == config.orbit)
    expected = build_stage4_reference_config(orbit, config.assessment_mode, profile=profile)
    # Older inputs selected the v3 grid only via --mission-gl4. The actual
    # grid, response and IRENE replay pins below are mandatory in both cases.
    expected = replace(expected, irene_full_mission=model == "9")
    if config not in (expected, replace(expected, mission_grid_v3=True)):
        raise ValueError("Unexpected mission parameters.")
    mode = config.assessment_mode.value
    key = (orbit.name, mode)
    peak = mode == "peak"
    pins = {k: v for e in result.log.entries for k, v in e.details}
    if pins.get("mission_gl4_sha256") != gl4 or pins.get("mission_grid") != "v3_level2":
        raise ValueError("Missing mission pins.")
    if gl4 != GL4 and not config.mission_grid_v3:
        raise ValueError("Local GL4 requires an explicit mission grid.")
    if pins.get("irene_blocks_sha256") != (_APPROVED_SHA256 if model == "9" else None):
        raise ValueError("Wrong IRENE block replay.")
    by_id = {t.table_id: t for t in result.output_tables}
    cov = by_id[COVERAGE_TABLE_ID]
    if (
        len(by_id) != len(result.output_tables)
        or len(cov.rows) != 55
        or spectral_coverage_table(result) != cov
    ):
        raise ValueError("Invalid or stale coverage.")
    totals, sources, lets, belts = refs
    seen = set()
    for t in result.output_tables:
        md = dict(t.metadata)
        if md.get("location") != "on_orbit":
            continue
        src = md["source"]
        z = int(md["species_z"]) if md["particle"] == "hze" else int(md["particle"] == "proton")
        if (src, z) in seen or md["assessment_mode"] != mode:
            raise ValueError("Duplicate or mixed incident products.")
        seen.add((src, z))
        ref = (
            belts["a" + ("p" if z else "e") + model, *key, 1]
            if src == "erb"
            else sources[*key, src, z]
        )
        if tuple(r.cells[0] for r in t.rows) != ref.x or t.columns[1].unit != ref.y_unit.value:
            raise ValueError(f"Different incident grid or unit: {t.table_id}")
        for row, v in zip(t.rows, ref.y, strict=True):
            compare(number(row.cells[1]), v, t.table_id)
    if len(seen) != 119:
        raise ValueError(f"Missing on-orbit ions: {len(seen)}/119")
    curves = {}
    report = []
    cols = [c.key for c in cov.columns]
    for row in cov.rows:
        fields = dict(zip(cols, row.cells, strict=True))
        d, no = number(fields["thickness_g_cm2"]), int(number(fields["item"]))
        b = by_id[str(fields["table_id"])]
        md = dict(b.metadata)
        role = (
            "diagnostic_peak_envelope"
            if peak and no in (9, 16)
            else ("diagnostic_proton_let" if no in (13, 14, 15) else "assessment")
        )
        if (
            (d, no) in curves
            or fields["mode"] != mode
            or fields["role"] != role
            or fields["status"] != "incomplete"
            or not fields["reason"]
        ):
            raise ValueError(f"Unknown, missing or mislabelled row: {fields}")
        ux = Unit.MEV if no <= 10 else Unit.LET
        uy = (
            (Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE)
            if no <= 10
            else (Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE)
        )
        if (
            tuple(c.unit for c in b.columns) != (ux.value, uy.value)
            or md["assessment_mode"] != mode
            or md["source"] != fields["source"]
        ):
            raise ValueError(f"Mixed units, sources or modes: {b.table_id}")
        if no not in (9, 16) and not json.loads(md["model_dataset_refs"]):
            raise ValueError(f"No data references: {b.table_id}")
        edges = tuple(json.loads(md["bin_edges"]))
        values = tuple(number(r.cells[1]) for r in b.rows)
        if (
            not values
            or len(edges) != len(values) + 1
            or any(not isfinite(y) or y < 0 for y in values)
            or any(not a < number(r.cells[0]) < z for r, a, z in zip(b.rows, edges, edges[1:]))
        ):
            raise ValueError(f"Invalid spectrum: {b.table_id}")
        curves[d, no] = (edges, values)
        counts = [v * (right - left) for v, left, right in zip(values, edges, edges[1:])]
        integral = fsum(counts)
        err = None
        if no in (6, 7, 8, 13, 14, 15):
            src = ("sep", "gcr", "ap" + model)[no - (6 if no < 10 else 13)]
            direct = totals[*key, src, d]
            err = compare(integral, direct["integral" if no < 10 else "let"], b.table_id)
            if no < 10:
                if edges != proton_windows()[src]:
                    raise ValueError("Wrong proton exit edges.")
                err = max(
                    err,
                    max(
                        compare(v, w, b.table_id)
                        for v, w in zip(counts, direct["counts"], strict=True)
                    ),
                )
        if no in (11, 12, 16):
            src = {11: "sep", 12: "gcr", 16: "gcr_plus_sep"}[no]
            err = compare(integral, lets[*key, src, d], b.table_id)
        if no == 10:
            electron = control._positive(belts["ae" + model, *key, 1], d, tables)[1]
            if edges != electron.bin_edges:
                raise ValueError("Wrong electron window.")
            err = max(compare(v, w, b.table_id) for v, w in zip(values, electron.y, strict=True))
        report.append(
            dict(
                item=no,
                thickness=d,
                role=role,
                unit=uy.value,
                integral=integral,
                relative_to_control=err,
                status=fields["status"],
                table=b.table_id,
            )
        )
    by_key = {(r["thickness"], r["item"]): r for r in report}
    for d in config.shielding.thicknesses_g_cm2:
        for i, parts in ((9, (6, 7, 8)), (16, (11, 12))):
            stats = check_sum(curves[d, i], [curves[d, n] for n in parts], require_union=i == 9)
            by_key[d, i].update(stats)
            if i == 9:
                # Unlike item 16, item 9 has no separate full-range integral reference.
                by_key[d, i]["relative_to_control"] = stats["sum_max_relative"]
    return dict(
        orbit=orbit.name,
        mode=mode,
        model=model,
        incident=len(seen),
        rows=report,
        release_allowed=False,
        blocks=pins.get("irene_blocks_sha256"),
        project_sha256=sha256(path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("projects", type=Path, nargs="*")
    cli.add_argument(
        "--matrix", type=Path, help="directory with the complete pinned 12-project run"
    )
    cli.add_argument("--folder", type=Path, default=Path("outputs/validation"))
    cli.add_argument("--local-checks", type=Path, help="current direct proton matrix, local API only")
    cli.add_argument("--checks-sha256", help="SHA-256 of --local-checks")
    cli.add_argument("--output", type=Path, required=True)
    opt = cli.parse_args()
    if bool(opt.projects) == bool(opt.matrix):
        cli.error("Supply individual projects or one --matrix directory.")
    if bool(opt.local_checks) != bool(opt.checks_sha256) or (opt.local_checks and not opt.matrix):
        cli.error("--local-checks and --checks-sha256 require a complete --matrix.")
    gl4 = GL4
    if opt.matrix:
        pins_file = opt.matrix / "inputs.json"
        if json.loads(pins_file.read_bytes()) != _pins():
            raise ValueError("Different runtime code or data since the CLI run.")
        cases = {
            f"{o}_{m}_{t}"
            for o in ("HEO", "LEO", "GEO")
            for m in "89"
            for t in ("peak", "cumulative")
        }
        runs = json.loads((opt.matrix / "runs.json").read_bytes())
        if len(runs) != 12 or {r["case"] for r in runs} != cases:
            raise ValueError("Expected 12 successful CLI runs.")
        opt.projects = [opt.matrix / f"{c}_out.json" for c in sorted(cases)]
        if opt.local_checks:
            gl4 = local_for(opt.matrix / "HEO_8_peak.json").fingerprint
            if any(r.get("local_gl4") != gl4 or r.get("project") != r["case"] + "_out.json"
                   for r in runs):
                raise ValueError("Local GL4 manifest differs from the current response recipe.")
    refs = references(opt.folder, local_checks=opt.local_checks, checks_sha256=opt.checks_sha256 or CHECKS)
    tables = load_normative_shielding_tables(include_hze=False)
    projects = []
    for path in opt.projects:
        v = audit(path, refs, tables, gl4=gl4)
        projects.append(v)
        print(
            path.name,
            len(v["rows"]),
            max(r["relative_to_control"] or 0 for r in v["rows"]),
            flush=True,
        )
    if len({(p["orbit"], p["mode"], p["model"]) for p in projects}) != len(projects):
        raise ValueError("Duplicate project.")
    if opt.matrix and any(
        p.name != f"{v['orbit']}_{v['model']}_{v['mode']}_out.json"
        for p, v in zip(opt.projects, projects, strict=True)
    ):
        raise ValueError("Project parameters do not match the CLI manifest.")
    write_new_json_report(
        opt.output,
        dict(
            projects=projects,
            gl4=gl4,
            checks=opt.checks_sha256 or CHECKS,
            inputs=control.MATRIX if opt.local_checks else ARCHIVE_MATRIX,
            runtime=_pins(),
            complete_matrix=bool(opt.matrix),
        ),
    )
