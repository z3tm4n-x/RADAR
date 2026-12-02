"""Conditional sub-floor He/Al transport bound on the archived OST-v4 spectra."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections.abc import Callable
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Any

from check_catima_al_floor import (
    BUNDLE_SHA, DEFAULT_INPUT, MATRIX_SHA, MISSING_GCR, MODES, ORBITS, SHIELDS, SOURCES,
)
from radar.core.types import SpectrumOrdinateBasis
from radar.shielding.catima_dataset import load_catima_hze_dataset
from radar.validation.candidate_transport import _source_integral
from radar.validation.proton_grid_sources import spectrum_from_json

R0_KIND = "conditional_catima_model_upper_not_physical"
DEFAULT_BUNDLE = Path("outputs/catima_runtime_100_20261201.json")
DEFAULT_MODEL = Path("outputs/validation/stage4_catima_he_subfloor_bound_20261202a.json")
MODEL_SHA = "2f2bdc7c29dcc29e8a45743082ca1140a97df67faf4bc61b464e1bb3813d9e78"


def _close(value: float, retained: float) -> None:
    if not isclose(value, retained, rel_tol=2e-13, abs_tol=0.):
        raise ValueError(f"He particle integral mismatch: {value} vs {retained}.")


def subfloor_band(
    d: float, r0_upper: float, x_min: float, x_max: float,
    inverse: Callable[[float], float], integrate: Callable[[float, float], float],
) -> tuple[float, float, float]:
    """Return original unresolved, conditional stopped lower, and sub-floor exit upper."""
    if any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in (d, r0_upper)):
        raise ValueError("Thickness and conditional range bound must be finite and nonnegative.")
    if not 0 < x_min < x_max:
        raise ValueError("Invalid source support.")
    lo_d = max(0., d-r0_upper)
    if r0_upper > 0 and d > 0 and lo_d == d:
        raise ValueError("Sub-floor path band narrower than numeric precision.")
    e1, e2 = inverse(lo_d), inverse(d)
    if lo_d < d and not e1 < e2:
        raise ValueError("Distinct coordinates collapsed during range inversion.")
    def clip(energy: float) -> float:
        return min(x_max, max(x_min, energy))
    e_lo, e_hi = clip(e1), clip(e2)
    unresolved = integrate(x_min, e_hi)
    stopped_lower = integrate(x_min, e_lo)
    # Direct local quadrature over the narrow band. Never subtract cumulative integrals.
    possible_exit = integrate(e_lo, e_hi)
    _close(fsum((stopped_lower, possible_exit)), unresolved)
    return unresolved, stopped_lower, possible_exit


def _conditional_model(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("Conditional model report SHA-256 mismatch before decoding.")
    model: dict[str, Any] = json.loads(raw)
    if (model["schema"] != "radar.catima.he4.subfloor_model.v1" or model["bundle_sha256"] != BUNDLE_SHA
            or model["absolute_physical_range_bound_verified"] is not False
            or model["normative_export_allowed"] is not False or model["table_floor_mev_per_source_a"] != .01
            or not 0 < model["al_analytic_upper_g_cm2"] <= model["al_rounded_upper_g_cm2"]
            or not 0 < model["si_max_electronic_let_mev_cm2_mg"] <= model["si_rounded_upper_mev_cm2_mg"] < 1):
        raise ValueError("Incompatible He model or no evidence that its sub-floor Si LET is <1.")
    return model


def other_ions_bound(group: list[dict[str, Any]], source: str) -> float:
    """Direct sum, avoiding cancellation when the unresolved mass is dominated by He."""
    seen, missing, terms = set(), set(), []
    for row in group:
        z = row["z"]
        if z in seen:
            raise ValueError("Duplicate ion within source/mode/shield.")
        seen.add(z)
        if row["missing_pair"]:
            if (row["values"] is not None or row["source_exactly_zero_on_declared_grid"] is not True
                    or row["source_integral"] != 0):
                raise ValueError("Missing ion may contribute to the finite source.")
            missing.add(z)
        elif z != 2:
            v = row["values"]["unresolved_low_residual_integral"]
            if not isfinite(v) or v < 0:
                raise ValueError("Invalid unresolved ion integral.")
            terms.append(v)
    if len(seen) != (91 if source == "gcr" else 24) or 2 not in seen or (
        missing != (set(MISSING_GCR) if source == "gcr" else set())
    ):
        raise ValueError("Incomplete ion roster.")
    return fsum(terms)


def run(matrix: Path, bundle: Path, model_report: Path) -> dict[str, Any]:
    model = _conditional_model(model_report)
    r0_upper = model["al_rounded_upper_g_cm2"]
    raw = matrix.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MATRIX_SHA:
        raise ValueError("Input matrix SHA-256 mismatch before decompression.")
    report = json.loads(gzip.decompress(raw))
    if report["bundle_sha256"] != BUNDLE_SHA or not report["gcr_lag_boundary_grid"]:
        raise ValueError("Mismatched event-aware v4 matrix or CATIMA bundle.")
    table = load_catima_hze_dataset(bundle, expected_sha256=BUNDLE_SHA).tables_by_z[2]
    if (table.mass_parameter_u, table.al_energy[0]) != (4., .01):
        raise ValueError("Unexpected isotope parameter or floor for He/Al.")
    rows = []
    for orbit_record in report["scenarios"]:
        level, = (record for record in orbit_record["levels"] if record["level"] == 4)
        he_cases = [r for r in level["hze_cases"] if r["z"] == 2]
        retained = {(r["key"], r["shield_g_cm2"]): r for r in he_cases}
        if len(he_cases) != len(retained) or len(retained) != 24:
            raise ValueError("Incomplete or duplicated He ledger.")
        for src, mode in product(SOURCES, MODES):
            key = f"{src}:{mode}:2"
            original, = (p for p in level["on_orbit_sources"] if p["key"] == key)
            s = spectrum_from_json(original["product"]["spectrum"])
            if (s.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE or s.bin_edges is not None
                    or s.species is None or s.species.atomic_number != 2 or s.species.mass_number != 4
                    or s.source.value != src or s.assessment_mode is None or s.assessment_mode.value != mode
                    or s.location is None or s.location.value != "on_orbit"
                    or original["integral_unit"] != MODES[mode]
                    or not table.al_energy[0] <= s.x[0] < s.x[-1] <= table.al_energy[-1]):
                raise ValueError("Wrong finite orbital He measure or outside CATIMA input domain.")
            incident = _source_integral(s, s.x[0], s.x[-1])
            _close(incident, original["integral"])
            for d in SHIELDS:
                c = retained[key, d]
                if (c["missing_pair"] or c["dataset_ref"] != table.dataset_ref
                        or c["integral_unit"] != MODES[mode] or c["status"] != "INCOMPLETE"):
                    raise ValueError("Missing or incompatible retained He calculation.")
                v = c["values"]
                _close(incident, v["source_integral"])
                u, stop, possible = subfloor_band(d, r0_upper, s.x[0], s.x[-1], table.energy_at_range,
                                                  lambda a, b: _source_integral(s, a, b))
                _close(u, v["unresolved_low_residual_integral"])
                _close(fsum((u, v["supported_exit_integral"])), incident)
                group = [r for r in level["hze_cases"] if (r["source"], r["mode"], r["shield_g_cm2"])
                         == (src, mode, d)]
                other = other_ions_bound(group, src)
                agg, = (r["values"] for r in level["hze_aggregates"]
                        if (r["source"], r["mode"], r["shield_g_cm2"]) == (src, mode, d))
                if any(agg[n] != 0 for n in ("outside_al_domain_integral", "outside_si_domain_integral",
                                              "missing_pair_input_integral")):
                    raise ValueError("Floor is not the only unresolved subpopulation.")
                _close(fsum((u, other)), agg["unresolved_low_residual_integral"])
                if d == 0 and (any((u, stop, possible)) or c["zero_energy_identity"] is not True):
                    raise ValueError("Zero-shield identity failed.")
                rows.append({"orbit": orbit_record["scenario"], "source": src, "mode": mode,
                             "shield_g_cm2": d, "integral_unit": MODES[mode], "he_input": incident,
                             "retained_supported_exit": v["supported_exit_integral"], "he_unresolved": u,
                             "conditional_stopped_lower": stop, "conditional_subfloor_exit_upper": possible,
                             "conditional_he_subfloor_contribution_at_let_ge_1": 0.0,
                             "conditional_other_ions_unresolved_upper_at_let_ge_1": other,
                             "retained_all_ions_unresolved": agg["unresolved_low_residual_integral"],
                             "possible_fraction_of_he_input": possible / incident if incident else None,
                             "possible_fraction_of_he_unresolved": possible / u if u else None})
    keys = {(r["orbit"], r["source"], r["mode"], r["shield_g_cm2"]) for r in rows}
    if len(rows) != len(keys) or keys != set(product(ORBITS, SOURCES, MODES, SHIELDS)):
        raise ValueError("The exact 72 reference He cases are required.")
    maxima = {}
    for label, scope in (("all", rows), ("0.01_g_cm2", [r for r in rows if r["shield_g_cm2"] == .01])):
        maxima[label] = {field: max((r for r in scope if r[field] is not None), key=lambda r: r[field])
                         for field in ("possible_fraction_of_he_input", "possible_fraction_of_he_unresolved")}
    return {"schema": "radar.stage4.conditional-he-al-floor.v1", "matrix_sha256": MATRIX_SHA,
            "bundle_sha256": BUNDLE_SHA, "model_report_sha256": MODEL_SHA,
            "r0_upper_g_cm2": r0_upper, "r0_bound_kind": R0_KIND, "r0_basis": model["assumption"],
            "he_subfloor_si_electronic_let_upper_mev_cm2_mg": model["si_rounded_upper_mev_cm2_mg"],
            "al_cutoff_mev_per_source_a": .01, "source_level": 4,
            "scope": "Conditional He CSDA and He electronic Si LET. Other ions retain their full"
                     " unresolved counting bound at all thresholds >=1 MeV cm2/mg. Finite orbital"
                     " source only; no physical classification, reaction losses or fragmentation.",
            "normative_export_allowed": False, "status": "INCOMPLETE", "maxima": maxima, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--model-report", type=Path, default=DEFAULT_MODEL,
                        help="Pinned model evidence; user-selected physical bounds are not accepted")
    parser.add_argument("--output", type=Path, help="Exclusive new JSON; default stdout")
    args = parser.parse_args()
    report = run(args.matrix, args.bundle, args.model_report)
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(data, end="")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(data)


if __name__ == "__main__":
    main()
