"""Bounded original-ATIMA U/Si check; generic stopping is not qualified LET.

Seven public physics requests and four source pages; immutable raw-byte cache.
No third-party code downloads or changes to production/native configuration.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_srim_source_overlap as io  # noqa: E402
import generate_catima_candidate as native  # noqa: E402
import gsi_atima_anchors as gsi  # noqa: E402

ENERGIES = (400., 500., 600., 700., 800., 900., 1000.)
FLAGS = {**gsi.FLAGS, "production_defaults_changed": False,
         "charge_model_selected": False, "bare_charge_is_uncertainty_bound": False}
RAW_SCHEMA = "radar.gsi_si_charge.raw.v1"
PATHS = ("scripts/gsi_si_charge_comparison.py", "scripts/fetch_gsi_si_charge.ps1",
         "scripts/gsi_atima_anchors.py", "scripts/compare_srim_source_overlap.py")


def plan() -> dict[str, Any]:
    requests = [{"z": 92, "mass_parameter_u_decimal": "238", "material_z": 14,
                 "energy_mev_per_nucleon": e} for e in ENERGIES]
    return {"schema_version": "radar.gsi_si_charge.plan.v1", "requests": requests,
            "urls": [*gsi.SOURCE_URLS, *(gsi.request_url(r) for r in requests)]}


def code_pins() -> dict[str, str]:
    return {p: native.sha256(ROOT / p) for p in PATHS}


def _flags(value: dict[str, Any]) -> None:
    if any(type(value.get(k)) is not type(v) or value[k] != v for k, v in FLAGS.items()):
        raise ValueError("Diagnostic-only flags changed.")


def validate_raw(raw: dict[str, Any]) -> list[dict[str, Any]]:
    _flags(raw)
    if (raw.get("schema_version") != RAW_SCHEMA or raw.get("plan") != plan()
            or raw.get("code_sha256") != code_pins()
            or raw.get("production_sha256") != native.production_hashes()
            or len(raw.get("source_evidence", [])) != 4
            or len(raw.get("responses", [])) != 7):
        raise ValueError("Collection plan, pins or completeness changed.")
    for evidence, url in zip(raw["source_evidence"], gsi.SOURCE_URLS, strict=True):
        gsi._validate_evidence(evidence, url)
    form = raw["source_evidence"][1]["text"]
    if 'action="atima14_script.cgi"' not in form or "V1.41" not in form:
        raise ValueError("Original ATIMA V1.41 CGI route missing from source form.")
    return [gsi.parse_response(gsi._validate_evidence(evidence, gsi.request_url(request)), request)
            for evidence, request in zip(raw["responses"], plan()["requests"], strict=True)]


def collect(cache: Path) -> dict[str, Any]:
    pins, production = code_pins(), native.production_hashes()
    cache = cache.resolve()
    if not cache.is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("Raw cache must be inside workspace outputs.")
    evidence = []
    for i, url in enumerate(plan()["urls"], 1):
        evidence.append(gsi.cached_fetch(url, cache))
        print(f"Retained original GSI response {i}/11", flush=True)
    raw = {"schema_version": RAW_SCHEMA, **FLAGS, "plan": plan(),
           "code_sha256": pins, "production_sha256": production,
           "source_evidence": evidence[:4], "responses": evidence[4:]}
    validate_raw(raw)
    io.same(code_pins(), pins, "unchanged acquisition implementation")
    io.same(native.production_hashes(), production, "unchanged production during collection")
    return raw


def read_native(path: Path, sha: str) -> dict[str, Any]:
    import probe_si_charge_controls as charge
    result: dict[str, Any] = charge.read_verified(path, sha)
    return result


def compare(raw_path: Path, raw_sha: str, native_path: Path, native_sha: str) -> dict[str, Any]:
    pins, production = code_pins(), native.production_hashes()
    verifier_path = ROOT / "scripts/probe_si_charge_controls.py"
    verifier_sha = native.sha256(verifier_path)
    raw = io.read_pinned(raw_path, raw_sha)
    parsed = validate_raw(raw)
    report = read_native(native_path, native_sha)
    rows = []
    for request, response, original in zip(plan()["requests"], raw["responses"], parsed, strict=True):
        e = request["energy_mev_per_nucleon"]
        found = [r for r in report["rows"] if r["energy_mev_per_source_a"] == e]
        if len(found) != 1:
            raise ValueError("Expected exactly one native row for each GSI energy.")
        variants = found[0]["variants"]
        if set(variants) != {"pierce_blann", "bare"}:
            raise ValueError("Only the declared native charge configurations are compared.")
        s = float(original["stopping_mev_cm2_g_decimal"])
        half = float(gsi._half_resolution(Decimal(original["stopping_mev_cm2_mg_decimal"])) * 1000)
        differences = {}
        for label, values in variants.items():
            difference = {}
            for component in ("electronic", "nonradiative", "total"):
                value = values[f"{component}_mev_cm2_g"]
                difference[component] = {"percent_of_gsi": 100*(value/s-1),
                    "gsi_print_rounding_interval_percent": [100*(value/(s+half)-1), 100*(value/(s-half)-1)]}
            differences[label] = difference
        rows.append({"request": request, "gsi": original,
            "raw_response_sha256": response["sha256"], "native_variants": variants,
            "native_vs_generic_gsi": differences, "gsi_half_print_unit_mev_cm2_g": half,
            "charge_in_native_minus_gsi": {label: values["effective_charge"]-float(original["charge_in_out_decimal"][0])
                                           for label, values in variants.items()}})
    io.same(code_pins(), pins, "unchanged comparison implementation")
    io.same(native.production_hashes(), production, "unchanged production during comparison")
    if native.sha256(verifier_path) != verifier_sha:
        raise ValueError("Native verifier changed during comparison.")
    for path, sha in ((raw_path, raw_sha), (native_path, native_sha)):
        if native.sha256(path) != sha:
            raise ValueError("Evidence changed during comparison.")
    return {"schema_version": "radar.gsi_si_charge.comparison.v1", **FLAGS,
        "code_sha256": pins, "native_report_sha256": native_sha, "raw_report_sha256": raw_sha,
        "native_verifier_sha256": verifier_sha,
        "production_sha256": production, "rows": rows,
        "limitations": ["Original GSI generic stopping has no established electronic/nuclear decomposition.",
            "Interface V1.41 and returned model label are preserved separately.",
            "GSI and local CATIMA share LS ancestry; not independent experimental validation.",
            "PB and fully-stripped Q=92 are separate fixed configurations, not fitted charge or uncertainty bounds.",
            "Local ATIMA14 charge is unavailable in the pinned GLOBAL-off build and is not invoked.",
            "No Al path-range, low-energy or full-ion qualification follows from these seven U/Si points."]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "collect", "compare"), required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--raw-sha256")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--native-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.mode == "plan":
        result = plan()
    elif args.mode == "collect":
        result = collect(args.cache or ROOT / "outputs/si_charge_gsi_responses_20261201")
    else:
        if any(v is None for v in (args.raw, args.raw_sha256, args.native, args.native_sha256)):
            parser.error("Comparison needs both input paths and SHA256 values.")
        result = compare(args.raw, args.raw_sha256, args.native, args.native_sha256)
    io.write_new(args.output, result)
    print({"output": str(args.output), "sha256": native.sha256(args.output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
