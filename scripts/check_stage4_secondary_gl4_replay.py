"""Fold the authenticated 0.1 g/cm² bin-local transport cache with current v4 GCR inputs.

The old spectra and normalization are never reused. This is a separate numerical
method from ordinary centre quadrature and shared-depth partitioning.
"""
from __future__ import annotations

import argparse
import hashlib
from math import fsum, isclose
from pathlib import Path
from typing import Any

import stage4_secondary_batch_inputs as archive
import verify_proton_three_orbit_replay as audit
from radar.validation.report_io import write_new_json_report

DIR = archive.BASE / "outputs/validation"
BASELINE = DIR / "proton_incident_panels_bin_local48_20261202.json"
CERT = DIR / "proton_full_bin_depth_cache_verified_20261202.json"
JOB = DIR / "proton_full_bin_depth_job_20261202"


def check_panels(source: dict[str, Any], panels: list[dict[str, Any]]) -> dict[str, float]:
    """Same domain, every source breakpoint, no newly active historical zero panels."""
    xs = source["x"]
    if (not panels or (xs[0], xs[-1]) != (panels[0]["lower_mev"], panels[-1]["upper_mev"])
            or any(a["upper_mev"] != b["lower_mev"] for a, b in zip(panels, panels[1:]))
            or any(p["upper_mev"] <= p["lower_mev"] for p in panels)
            or not set(xs).issubset({p["lower_mev"] for p in panels} | {xs[-1]})):
        raise ValueError("Panel range or retained source breakpoints are incompatible.")
    mass: dict[str, list[float]] = {k: [] for k in ("evaluate", "omitted_unsupported", "source_zero")}
    for p in panels:
        lo, hi, kind = p["lower_mev"], p["upper_mev"], p["classification"]
        if kind not in mass:
            raise ValueError("Unknown panel classification.")
        yl, yr = audit.point_value(source, lo), audit.point_value(source, hi)
        if kind == "source_zero" and (yl != 0 or yr != 0):
            raise ValueError("Newly nonzero panel: no old response can be used.")
        mass[kind].append((hi-lo)*(.5*yl+.5*yr))
    return {k: fsum(v) for k, v in mass.items()}


def run() -> dict[str, Any]:
    base = audit.read_pinned(BASELINE, audit.GEO_SHA)
    cert = audit.read_pinned(CERT, audit.CACHE_AUDIT_SHA)
    responses, context, _ = audit.load_cache(JOB, cert)
    required = ("src/radar/shielding/proton_al.py", "src/radar/shielding/proton_al_secondary.py",
                "src/radar/shielding/proton_al_survival.py", "src/radar/shielding/proton_bin_depth.py",
                "src/radar/shielding/proton_incident_panels.py", "src/radar/shielding/stopping_tables.py",
                "src/radar/shielding/resources.py", "src/radar/nuclear/tendl.py",
                "src/radar/data/normative/stopping/proton_al_range.csv",
                "src/radar/data/normative/tendl/p_al27_mf3_xs.csv",
                "src/radar/data/normative/tendl/p_al27_mf6_proton_pdf.csv",
                "src/radar/data/normative/tendl/p_al27_mf6_proton_yield.csv")
    for name in required:
        if context["pins"][name] != audit.digest(archive.BASE / name):
            raise ValueError(f"Different kernel or transport code: {name}")
    opts = context["controls"]
    if (opts["depth_steps"], opts["survival_integration_steps"], opts["thickness_g_cm2"]) != (48, 64, .1):
        raise ValueError("Incorrect depth, survival or shield.")
    panels = base["diagnostics"]["panel_records"]
    energies = list(dict.fromkeys(e for p in panels if p["classification"] == "evaluate"
                                  for e, _, _ in audit.panel_samples(p["lower_mev"], p["upper_mev"])))
    if (len(energies) != 1916 or set(responses) != set(energies)
            or hashlib.sha256(audit.canonical(energies)).hexdigest() != audit.REQUEST_SHA):
        raise ValueError("The exact full response plan must match.")
    inputs = archive.levels()
    rows = []
    for level, batch in inputs.items():
        for (orbit, src, mode), spectrum in sorted(batch.items()):
            if src != "gcr":
                continue
            data = {"x": spectrum.x, "y": spectrum.y}
            masses = check_panels(data, panels)
            if not isclose(fsum(masses.values()), spectrum.integral_conserved(), rel_tol=2e-13):
                raise ValueError("Account for every finite source panel, including unknown contributions.")
            counts = audit.fold_source_from_cache(data, panels, responses)
            rows.append({"orbit": orbit, "source": src, "mode": mode, "level": level, "counts": counts,
                         "xy_sha256": hashlib.sha256(audit.canonical([spectrum.x,spectrum.y])).hexdigest(),
                         "quantity": spectrum.quantity.value, "unit": "cm^-2 s^-1" if mode == "peak" else "cm^-2",
                         "source_panel_integrals": masses, "integral_native_window": fsum(counts)})
    if len(rows) != 12:
        raise ValueError("Expected 12 native-grid v4 GCR folds.")
    return {"schema": "radar.stage4.secondary-gcr-v4-cached-binlocal-gl4.v1",
            "matrix_sha": archive.MATRIX_SHA, "certificate_sha": audit.CACHE_AUDIT_SHA,
            "historical_panel_source_report_sha": audit.GEO_SHA, "context_sha": audit.CONTEXT_SHA,
            "request_sha": audit.REQUEST_SHA, "reused_responses": len(responses), "new_response_calls": 0,
            "controls": opts, "exact_monoenergetic_response_not_interpolated": True, "time_factor": "none",
            "status": "INCOMPLETE", "normative_export_allowed": False,
            "exclusions": {"sep": "source knots/domain not contained by archived panels",
                           "erb": "0.2 MeV source floor below 1 MeV archived domain; unaligned knots"},
            "scope": "Native archived output edges only; not the ordinary 81 output edges. Unknown "
                     "reaction panels give no modeled counts, not a physical zero.",
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_new_json_report(args.output, run())
