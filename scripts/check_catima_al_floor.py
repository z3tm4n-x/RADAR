"""Audit the Al residual floor on the pinned OST-v4 event-aware CATIMA matrix."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Any


MATRIX_SHA = "0ee218ee05f423abdf5710991ab4cf5b47d330dfa87d006f6d2d31f2f34dfd6a"
BUNDLE_SHA = "a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283"
DEFAULT_INPUT = Path("outputs/validation/stage4_v4_event_grid4_20261202.json.gz")
ORBITS = ("LEO", "GEO", "HEO")
MODES = {"peak": "cm^-2 s^-1", "cumulative": "cm^-2"}
SHIELDS = (0., .01, .1, 1., 3., 10.)
SOURCES = ("gcr", "sep")
THRESHOLDS = (1, 5, 10, 20, 40, 60, 100)
MISSING_GCR = (84, 85, 86, 87, 88, 89, 91)


def _quantity(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError("Invalid integral in CATIMA ledger.")
    return float(value)


def _balance(a: float, b: float) -> None:
    if not isclose(a, b, rel_tol=2e-13, abs_tol=0.):
        raise ValueError(f"Particle balance mismatch: {a} versus {b}.")


def summarize_row(orbit: str, a: dict[str, Any]) -> dict[str, Any]:
    src, mode, shield = a["source"], a["mode"], a["shield_g_cm2"]
    if mode not in MODES or a["integral_unit"] != MODES[mode] or src not in SOURCES:
        raise ValueError("Source, mode or integral units differ from the matrix contract.")
    if a["status"] != "INCOMPLETE" or a["source_integral_scope"] != "all_requested_ions" or (
        a["transport_metric_scope"] != "available_pairs_only"
    ):
        raise ValueError("Missing or qualified data cannot be silently reclassified.")
    expected_count = {"gcr": 91, "sep": 24}[src]
    missing = () if src == "sep" else MISSING_GCR
    if (a["requested_ion_count"] != expected_count or tuple(a["missing_ions"]) != missing
            or a["supported_ion_count"] != expected_count - len(missing)):
        raise ValueError("Unexpected ion inventory.")
    v = {k: _quantity(x) for k, x in a["values"].items()}
    incident = v["source_integral"]
    _balance(incident, _quantity(a["input_integral_all_requested"]))
    floor = v["unresolved_low_residual_integral"]
    supported = v["supported_exit_integral"]
    represented = v["represented_integral"]
    mapped = v["mapped_let_integral"]
    # This report is scoped to the pinned finite input and the complete diagnostic
    # energy/LET windows. If coverage changes, a floor-only bound no longer suffices.
    for k in ("missing_pair_input_integral", "outside_al_domain_integral",
              "below_output_window_integral", "above_output_window_integral", "outside_si_domain_integral"):
        if v[k] != 0:
            raise ValueError(f"Nonzero {k}: floor is not the only unresolved integral.")
    _balance(incident, fsum((floor, supported)))
    _balance(represented, supported)
    _balance(mapped, supported)
    if not incident or (shield == 0 and floor != 0):
        raise ValueError("Positive source and exact zero-shield identity required.")
    threshold_counts = [v[f"let_ge_{t}"] for t in THRESHOLDS]
    if any(b > a and not isclose(a, b, rel_tol=2e-13)
           for a, b in zip([mapped, *threshold_counts], threshold_counts)):
        raise ValueError("LET threshold counts must be nonincreasing.")
    return {"orbit": orbit, "source": src, "mode": mode, "al_g_cm2": shield,
            "integral_unit": MODES[mode], "input": incident, "unresolved": floor,
            "unresolved_fraction_of_input": floor/incident,
            "supported_exit_ge_floor": supported, "represented_energy": represented,
            "represented_fraction_of_input": represented/incident, "mapped_si_let": mapped,
            "supported_let_ge_threshold": dict(zip(map(str, THRESHOLDS), threshold_counts, strict=True))}


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    if (report["bundle_sha256"] != BUNDLE_SHA or report["gcr_lag_boundary_grid"] is not True
            or report["preflight"]["levels"] != [1, 2, 4] or report["time_multiplier"] != "none"
            or report["schema_version"] != "radar.stage4.source-grid-matrix.v1"
            or report["normative_export_allowed"] is not False):
        raise ValueError("Expected the pinned event-aware, finite-source CATIMA matrix.")
    rows: list[dict[str, Any]] = []
    for s in report["scenarios"]:
        levels = [v for v in s["levels"] if v["level"] == 4]
        if len(levels) != 1:
            raise ValueError("Expected one finest source level per orbit.")
        # Source maxima are not guaranteed to be simultaneous. Do not combine them.
        level = levels[0]
        for aggregate in level["hze_aggregates"]:
            if aggregate["source"] == "gcr_plus_sep":
                continue
            row = summarize_row(s["scenario"], aggregate)
            ions = [c for c in level["hze_cases"] if
                    (c["source"], c["mode"], c["shield_g_cm2"]) ==
                    (row["source"], row["mode"], row["al_g_cm2"])]
            contributions = {c["z"]: _quantity(c["values"]["unresolved_low_residual_integral"])
                             for c in ions if not c["missing_pair"]}
            if (len(ions) != aggregate["requested_ion_count"] or
                    len({c["z"] for c in ions}) != len(ions) or
                    sorted(c["z"] for c in ions if c["missing_pair"]) != aggregate["missing_ions"] or
                    any(c["values"] is not None or not c["source_exactly_zero_on_declared_grid"]
                        for c in ions if c["missing_pair"])):
                raise ValueError("Individual missing/represented primary inputs do not match the aggregate.")
            _balance(fsum(contributions.values()), row["unresolved"])
            row["largest_floor_contributor"] = None
            if row["unresolved"] > 0:
                z = max(contributions, key=contributions.__getitem__)
                row["largest_floor_contributor"] = {
                    "z": z, "integral": contributions[z], "fraction_of_unresolved": contributions[z]/row["unresolved"]}
            rows.append(row)
    keys = {(r["orbit"], r["source"], r["mode"], r["al_g_cm2"]) for r in rows}
    if len(keys) != len(rows) or keys != set(product(ORBITS, SOURCES, MODES, SHIELDS)):
        raise ValueError("Missing or duplicate orbit/source/mode/shield.")
    maxima = {src: max((r for r in rows if r["source"] == src),
                        key=lambda r: r["unresolved_fraction_of_input"]) for src in SOURCES}
    return {"schema": "radar.stage4.catima-al-floor.v1", "input_matrix_sha256": MATRIX_SHA,
            "bundle_sha256": BUNDLE_SHA, "source_level": 4,
            "source_domains": report["preflight"]["finite_point_source_domains"],
            "al_exit_floor_mev_per_source_a": .01, "let_threshold_unit": "MeV cm2/mg",
            "missing_gcr_pairs_with_zero_model_input": list(MISSING_GCR),
            "status": "INCOMPLETE", "normative_export_allowed": False,
            "interpretation": [
                "Only finite-source primary HZE; no proton, fragmentation or reaction secondaries.",
                "Unresolved primaries may be stopped OR emerge below 0.01 MeV/source A.",
                "The floor cannot add primaries to exit energy >=0.01 in this bounded CSDA operator.",
                "For all-energy Si LET above any threshold, unknown addition lies between zero and "
                "unresolved in the row units (counting bound only, not a physical uncertainty).",
            ], "max_unresolved_fraction_rows": maxima, "rows": rows}


def run(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MATRIX_SHA:
        raise ValueError("Input matrix SHA-256 mismatch before decompression.")
    return summarize(json.loads(gzip.decompress(raw)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, help="Exclusive new JSON; default stdout")
    args = parser.parse_args()
    data = json.dumps(run(args.matrix), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(data, end="")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(data)


if __name__ == "__main__":
    main()
