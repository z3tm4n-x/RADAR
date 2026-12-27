"""Step 4.6, item 9: grid convergence on the *common* proton energy window.

Use counts from 4.5, including primary survival and secondaries exactly once.
No new physical model, extension outside the common window or time factor.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import re

from radar.report_io import write_new_json_report
from radar.shielding.mission_grids import proton_windows
from scripts.check_mission_gl4 import ARCHIVE_MATRIX
from scripts.check_mission_project import CHECKS, GL4, Grid, Row, compare
from scripts.check_stage45_matrix import measure

# Complete second CLI matrix after per-bin sum checks. Not the historical first run.
MATRIX = "9876bf9d2d91f72898acee9a863e9c4837cbe13470204c06391ed024ab177a18"
AXES = ("sep", "gcr", "incident", "depth", "exit")


def project_counts(native: Grid, counts: Grid, edges: Grid) -> Grid:
    """Split native counts proportionally; never bridge a native edge or extrapolate."""
    if (
        not counts
        or len(native) != len(counts) + 1
        or len(edges) < 2
        or any(not isfinite(y) or y < 0 for y in counts)
        or any(not isfinite(x) for x in (*native, *edges))
        or any(a >= b for a, b in zip(native, native[1:]))
    ):
        raise ValueError("Invalid input histogram")
    parts = []
    for a, b in zip(edges, edges[1:]):
        i = bisect_right(native, a) - 1
        if not (0 <= i < len(counts) and a < b <= native[i + 1]):
            raise ValueError("Outside support or missing native edge")
        parts.append(counts[i] * ((b - a) / (native[i + 1] - native[i])))
    return tuple(parts)


def compare_counts(base: Grid, refined: Grid, edges: Grid) -> Row:
    if len(base) + 1 != len(edges):
        raise ValueError("Wrong number of intervals")
    bins = [measure(x, y) for x, y in zip(base, refined, strict=True)]
    return dict(
        total=measure(fsum(base), fsum(refined)),
        both_zero=sum(v["status"] == "UNSCORED" for v in bins),
        worst_bin_pct=max((v["percent"] for v in bins if v["percent"] is not None), default=None),
        exceptions=[
            dict(low=edges[i], high=edges[i + 1], **v)
            for i, v in enumerate(bins)
            if v["status"] == "FAILED"
        ],
    )


def _read(path: Path, expected: str) -> Row:
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f"Different control: {path.name}")
    result: Row = json.loads(blob)
    return result


def build(folder: Path) -> Row:
    """Exact replay of the archived step 4.6 reports (including output bytes)."""
    controls = _read(folder / "s45_all_checks.json", CHECKS)
    matrix = _read(folder / "s46_reaudit02.json", MATRIX)
    return _compare(controls, matrix, CHECKS, MATRIX, GL4, ARCHIVE_MATRIX)


def build_pinned(
    *, checks: Path, checks_sha256: str, audit: Path, audit_sha256: str,
    gl4_sha256: str, inputs_sha256: str,
) -> Row:
    """Bind a fresh project audit to the same orbit matrix and transport run."""
    if not all(re.fullmatch("[0-9a-f]{64}", pin) for pin in (gl4_sha256, inputs_sha256)):
        raise ValueError("Expected SHA-256 pins for GL4 and orbital inputs")
    result = _compare(
        _read(checks, checks_sha256), _read(audit, audit_sha256),
        checks_sha256, audit_sha256, gl4_sha256, inputs_sha256,
    )
    return dict(result, gl4=gl4_sha256, inputs=inputs_sha256)


def _compare(
    controls: Row, matrix: Row, checks_pin: str, audit_pin: str, gl4_pin: str, inputs_pin: str,
) -> Row:
    if (
        matrix["complete_matrix"] is not True or matrix["checks"] != checks_pin
        or matrix["gl4"] != gl4_pin or matrix["inputs"] != inputs_pin
        or len(matrix["projects"]) != 12
        or any(p["release_allowed"] is not False for p in matrix["projects"])
    ):
        raise ValueError("Not the checked project series")
    if (
        controls["schema"] != "radar.stage45.all_sources_checks.v1"
        or controls["time_factor"] != "none" or controls["status"] != "INCOMPLETE"
        or controls["normative_export_allowed"] is not False
        or controls["physical_accuracy_verified"] is not False
    ):
        raise ValueError("Not a diagnostic transport run on unscaled source spectra")
    saved = {
        (p["orbit"], p["mode"], "ap" + p["model"], r["thickness"]): r
        for p in matrix["projects"]
        for r in p["rows"]
        if r["item"] == 9
    }
    spectra = {
        (r["orbit"], r["mode"], r["shield_g_cm2"], r["source"], r["level"], r["run"]): r
        for r in controls["combined"]
    }
    if (
        len(saved) != 60 or len(spectra) != 720 or len(controls["combined"]) != 720
        or any(sum(r["item"] == 9 for r in p["rows"]) != 5 for p in matrix["projects"])
    ):
        raise ValueError("Missing or repeated scenarios")
    grids = proton_windows()
    results = []
    for (orbit, mode, belt, d), row in saved.items():
        if (
            orbit not in ("LEO", "GEO", "HEO") or mode not in ("peak", "cumulative")
            or belt not in ("ap8", "ap9") or d not in (0.01, 0.1, 1.0, 3.0, 10.0)
            or row["status"] != "incomplete"
            or row["role"] != ("diagnostic_peak_envelope" if mode == "peak" else "assessment")
            or row["unit"] != ("cm^-2 s^-1 MeV^-1" if mode == "peak" else "cm^-2 MeV^-1")
        ):
            raise ValueError("Unexpected item 9 scenario, time basis or peak role")
        names = ("sep", "gcr", belt)
        lo = max(grids[s][0] for s in names)
        hi = min(grids[s][-1] for s in names)
        edges = tuple(sorted({e for s in names for e in grids[s] if lo <= e <= hi}))
        if len(edges) - 1 != row["sum_positive_bins"] + row["sum_both_zero_bins"]:
            raise ValueError("Common grid disagrees with mission")

        def counts(axis: str) -> Grid:
            parts = []
            for s in names:
                level = 1 if s == belt else 4 if axis == s else 2
                variant = "base" if axis in ("sep", "gcr") else axis
                ref = spectra[orbit, mode, d, s, level, variant]
                if row["unit"] != ref["unit"] + " MeV^-1":
                    raise ValueError("Not the same time basis")
                parts.append(project_counts(grids[s], tuple(ref["counts"]), edges))
            return tuple(map(fsum, zip(*parts, strict=True)))

        base = counts("base")
        err = compare(fsum(base), row["integral"], "Item 9")
        results.append(
            dict(
                orbit=orbit,
                mode=mode,
                belt=belt,
                thickness=d,
                role=row["role"],
                unit=row["unit"],
                window_mev=(lo, hi),
                bins=len(base),
                base_relative=err,
                checks={axis: compare_counts(base, counts(axis), edges) for axis in AXES},
            )
        )
    return dict(
        schema="radar.stage46.proton_sum.v1",
        checks=checks_pin,
        matrix=audit_pin,
        status="INCOMPLETE",
        normative_export_allowed=False,
        results=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, help="Pinned historical step 4.6 only")
    cli.add_argument("--checks", type=Path)
    cli.add_argument("--checks-sha256")
    cli.add_argument("--audit", type=Path)
    cli.add_argument("--audit-sha256")
    cli.add_argument("--gl4-sha256")
    cli.add_argument("--inputs-sha256")
    cli.add_argument("--output", type=Path, required=True)
    opt = cli.parse_args()
    pins = (
        opt.checks, opt.checks_sha256, opt.audit, opt.audit_sha256, opt.gl4_sha256, opt.inputs_sha256,
    )
    if any(v is not None for v in pins):
        if not all(pins) or opt.folder is not None:
            cli.error("Supply both reports and all four SHA-256 pins, without --folder")
        report = build_pinned(
            checks=opt.checks, checks_sha256=opt.checks_sha256,
            audit=opt.audit, audit_sha256=opt.audit_sha256,
            gl4_sha256=opt.gl4_sha256, inputs_sha256=opt.inputs_sha256,
        )
    else:
        report = build(opt.folder or Path("outputs/validation"))
    write_new_json_report(opt.output, report)
    for axis in AXES:
        items = [r["checks"][axis] for r in report["results"]]
        print(
            axis,
            {
                s: sum(r["total"]["status"] == s for r in items)
                for s in ("PASSED", "FAILED", "UNSCORED")
            },
            "bins >=1% or unpaired zeros:",
            sum(len(r["exceptions"]) for r in items),
        )
