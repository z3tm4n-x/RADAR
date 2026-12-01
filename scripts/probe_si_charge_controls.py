"""Bounded U/Si charge sensitivity; bare charge is a counterfactual, not a bound.

The authenticated wheel declares GLOBAL disabled. Its atima14 path asserts
without GLOBAL and is never invoked. No compilation or installation occurs.
"""
from __future__ import annotations

import argparse
from math import isclose
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(folder))
import probe_si_threshold_controls as prior  # noqa: E402
import build_paired_stopping_controls as paired  # noqa: E402
import compare_srim_source_overlap as io  # noqa: E402
import generate_catima_candidate as native  # noqa: E402
import run_srim_hze_products as sources  # noqa: E402
from generate_astar_helium_controls import _elemental_i_values, _number  # noqa: E402
from generate_iaea_stopping_controls import _material_values  # noqa: E402

PRIOR_FILE = "si_threshold_controls_final_20261201.json"
PRIOR_SHA = "ba49d197a79606c59bdf480129e2c5bcf98d72db7c8301d2f0afb35e78fce040"
BUILD_HEADER = "research/ion_stopping_20261031/runtime/include/catima/build_config.h"
VARIANTS = {"pierce_blann": 1, "bare": 0}
COMPONENTS = ("electronic", "nonradiative", "total", "nuclear", "radiative")
FIELDS = {"effective_charge", *(f"{name}_mev_cm2_g" for name in COMPONENTS)}
FLAGS = {**prior.FLAGS, "charge_model_selected": False, "bare_charge_is_physical_bound": False}


def feature_policy(header: str, calculation_source: str, configuration_source: str) -> dict[str, Any]:
    """Fail closed before invoking any configuration requiring unavailable GLOBAL."""
    active = re.sub(r"/\*.*?\*/|//[^\n]*", "", header, flags=re.S)
    if re.search(r"^\s*#\s*define\s+GLOBAL\b", active, re.M):
        raise ValueError("Changed GLOBAL-enabled build is outside the pinned diagnostic scope.")
    if "/* #undef GLOBAL */" not in header:
        raise ValueError("The retained build must explicitly declare GLOBAL disabled.")
    start = calculation_source.index("double z_eff_atima14(")
    end = calculation_source.index("return qmean;", start)
    body = calculation_source[start:end]
    if ("double qmean = 0.0;" not in body or "#ifdef GLOBAL" not in body
            or re.search(r"#else\s+assert\(false\);\s+#endif", body) is None):
        raise ValueError("The known unsupported atima14 source path changed.")
    for symbol, value in (("none", 0), ("pierce_blann", 1), ("atima14", 7)):
        if re.search(rf"\b{symbol}\s*=\s*{value}\s*[,\n]", configuration_source) is None:
            raise ValueError("Charge enumeration changed.")
    return {"available": False, "native_calls_performed": 0, "global_declared_enabled": False,
        "enum_value": 7, "reason": "packaged build_config.h disables GLOBAL; atima14 is not eligible or invoked; pinned source asserts without GLOBAL",
        "release_build_risk": "if assertions are disabled the unsupported function can return initial zero charge",
        "backend_info_is_not_feature_detection": True}


def features() -> dict[str, Any]:
    header = ROOT / BUILD_HEADER
    result = feature_policy(header.read_text(encoding="utf-8"),
        (native.SOURCE / "source/catima-1.91/src/calculations.cpp").read_text(encoding="utf-8"),
        (native.SOURCE / "source/catima-1.91/include/catima/config.h").read_text(encoding="utf-8"))
    return {**result, "build_header_path": BUILD_HEADER, "build_header_sha256": native.sha256(header),
            "wheel_members_authenticated_by": "generate_catima_candidate.verify_sources"}


def snapshot() -> dict[str, Any]:
    state = prior.snapshot()
    state["implementation_sha256"]["scripts/probe_si_charge_controls.py"] = native.sha256(Path(__file__))
    state["declared_build_header_sha256"] = native.sha256(ROOT / BUILD_HEADER)
    return state


def inputs() -> dict[str, Any]:
    previous = io.read_pinned(ROOT / "outputs" / PRIOR_FILE, PRIOR_SHA)
    if (previous.get("schema_version") != "radar.si_threshold_controls.v1"
            or any(previous.get(k) != v for k, v in prior.FLAGS.items())):
        raise ValueError("Retained threshold report contract changed.")
    for field in ("snapshot_before", "snapshot_after"):
        io.same(previous[field], prior.snapshot(), "retained threshold implementation/native/production snapshot")
    source_pins = sources._code_pins()
    io.same(previous["source_and_resource_sha256"], source_pins, "retained source pins")
    controls = paired.read_verified(ROOT / "outputs" / prior.CONTROL_FILE, prior.CONTROL_SHA)
    plan = prior.make_plan(controls)
    io.same(previous["plan"], plan, "retained threshold plan reconstructed from raw SRIM")
    source = prior.read_source(io.read_pinned(ROOT / "outputs" / prior.SOURCE_FILE, prior.SOURCE_SHA), source_pins)
    io.same(previous["input_spectrum"], source, "unchanged original cumulative U spectrum")
    io.same(previous["input_spectrum_sha256"], io.digest(io.encode(source)), "original input spectrum digest")
    return {"previous": previous, "plan": plan, "source": source,
            "features": features(), "source_pins": source_pins}


def configurations(backend: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    full, nonrad = {}, {}
    for variant, code in VARIANTS.items():
        full[variant] = native.configuration(backend)
        nonrad[variant] = native.configuration(backend, no_radiative=True)
        full[variant].z_effective = code
        nonrad[variant].z_effective = code
    return full, nonrad


def expected_configurations(previous: dict[str, Any], nonradiative: bool) -> dict[str, dict[str, Any]]:
    key = "nonradiative_configuration" if nonradiative else "backend_configuration"
    return {variant: {**previous[key], "z_effective": code} for variant, code in VARIANTS.items()}


def numeric_record(value: Any, variant: str, energy: float, material_mass: float) -> None:
    if not isinstance(value, dict) or set(value) != FIELDS or variant not in VARIANTS:
        raise ValueError("Exactly the two declared charge variants and fields are required.")
    values = {k: _number(value[k], k, positive=k not in ("nuclear_mev_cm2_g", "radiative_mev_cm2_g")) for k in FIELDS}
    if values["effective_charge"] > 92 or (variant == "bare" and values["effective_charge"] != 92):
        raise ValueError("Invalid charge, or bare projectile no longer has Q=92.")
    nuclear = native.nuclear_stopping(92, 238., 14, material_mass, energy)
    if (value["nuclear_mev_cm2_g"] != nuclear or value["radiative_mev_cm2_g"] != 0
            or value["total_mev_cm2_g"] != value["nonradiative_mev_cm2_g"]
            or value["electronic_mev_cm2_g"] != value["nonradiative_mev_cm2_g"]-nuclear):
        raise ValueError("Stopping components or fixed nuclear term changed.")


def boundary_effect(source: dict[str, Any], roots: dict[str, Any]) -> dict[str, Any]:
    x, y = source["x"], source["y"]
    full = prior.source_integral(x, y, x[0], x[-1])
    baseline = roots["pierce_blann"]["root_midpoint_mev_per_source_a"]
    bare = roots["bare"]["root_midpoint_mev_per_source_a"]
    contribution = prior.signed_interval(x, y, baseline, bare)
    return {"scope": "descending native threshold boundary only; no global LET spectrum or physical uncertainty bound",
        "integral_unit": "cm^-2 over five-year mission", "full_incoming_u_fluence": full,
        "pierce_blann_boundary_mev_per_source_a": baseline, "bare_boundary_mev_per_source_a": bare,
        "bare_minus_pierce_blann_boundary_contribution": contribution,
        "bare_minus_pierce_blann_percent_of_full_u": 100*contribution/full,
        "bracket_source_widths": {v: prior.source_integral(x, y, *r["final_bracket_mev_per_source_a"])
                                 for v, r in roots.items()}}


def evaluate(backend: Any, data: dict[str, Any]) -> dict[str, Any]:
    previous, plan = data["previous"], data["plan"]
    # This gate precedes construction of native configurations and every call.
    if data["features"]["available"] is not False or data["features"]["native_calls_performed"] != 0:
        raise ValueError("Only the GLOBAL-disabled, non-invoking atima14 policy is supported.")
    full, nonrad = configurations(backend)
    cfg = {v: dict(c.get()) for v, c in full.items()}
    ncfg = {v: dict(c.get()) for v, c in nonrad.items()}
    io.same(cfg, expected_configurations(previous, False), "fixed full configurations")
    io.same(ncfg, expected_configurations(previous, True), "fixed nonradiative configurations")
    material = backend.get_material(14)
    meta = _material_values(material, 14, _elemental_i_values()[14])
    io.same(meta, previous["material"], "unchanged silicon target")
    projectile = backend.Projectile(238., 92, 92)
    cache: dict[tuple[str, float], dict[str, Any]] = {}
    old = {r["energy_mev_per_source_a"]: r for r in previous["samples"]}

    def sample(variant: str, energy: float) -> dict[str, Any]:
        key = variant, energy
        if key in cache:
            return cache[key]
        if variant not in VARIANTS or not 400 <= energy <= 1000 or len(cache) >= 512:
            raise ValueError("Charge probe exceeds declared variant, energy or work bounds.")
        projectile.T(energy)
        q = _number(backend.z_effective(projectile, material.get_element(0), full[variant]), "effective charge", positive=True)
        total, nr = [_number(backend.dedx(projectile, material, c), "stopping", positive=True)
                     for c in (full[variant], nonrad[variant])]
        nuclear = native.nuclear_stopping(92, 238., 14, meta["atomic_mass_u"], energy)
        record = {"effective_charge": q, "total_mev_cm2_g": total, "nonradiative_mev_cm2_g": nr,
            "electronic_mev_cm2_g": nr-nuclear, "nuclear_mev_cm2_g": nuclear, "radiative_mev_cm2_g": total-nr}
        numeric_record(record, variant, energy, meta["atomic_mass_u"])
        if variant == "pierce_blann" and energy in old:
            io.same(q, old[energy]["effective_charge_pierce_blann"], "historical charge")
            for name in COMPONENTS:
                io.same(record[f"{name}_mev_cm2_g"], old[energy][f"native_{name}_mev_cm2_g"], "historical stopping")
        cache[key] = record
        return record

    rows = [{"energy_mev_per_source_a": e,
             "variants": {variant: sample(variant, e) for variant in VARIANTS}}
            for e in plan["fixed_anchor_energies"]]
    roots, checks = {}, {}
    for variant in VARIANTS:
        bracket = previous["native_crossing"]["initial_bracket_mev_per_source_a"] if variant == "pierce_blann" else [400., 1000.]
        nodes = [bracket[0]+(bracket[1]-bracket[0])*i/32 for i in range(33)]
        values = [sample(variant, e)["electronic_mev_cm2_g"]/1000 for e in nodes]
        if any(a <= b for a, b in zip(values, values[1:])):
            raise ValueError("Local descending native sample check failed.")
        checks[variant] = {"energy_mev_per_source_a": nodes, "electronic_let_mev_cm2_mg": values,
                           "uniform_monotonicity_claim": False}
        roots[variant] = prior.bisect_descending(lambda e: sample(variant, e)["electronic_mev_cm2_g"]/1000, *bracket)
    io.same(roots["pierce_blann"], previous["native_crossing"], "previous baseline native root replay")
    io.same({v: dict(c.get()) for v, c in full.items()}, cfg, "full configurations after evaluation")
    io.same({v: dict(c.get()) for v, c in nonrad.items()}, ncfg, "nonradiative configurations after evaluation")
    io.same(_material_values(material, 14, _elemental_i_values()[14]), meta, "material after evaluation")
    return {"rows": rows, "configurations": cfg, "nonradiative_configurations": ncfg, "material": meta,
        "roots": roots, "local_descending_sample_checks": checks,
        "native_samples": [{"variant": v, "energy_mev_per_source_a": e, "values": cache[v, e]}
                           for v, e in sorted(cache)], "native_sample_count": len(cache),
        "source_boundary_effect": boundary_effect(data["source"], roots)}


def validate_report(report: Any, data: dict[str, Any] | None = None, state: dict[str, Any] | None = None) -> None:
    data = inputs() if data is None else data
    state = snapshot() if state is None else state
    previous, plan = data["previous"], data["plan"]
    if (not isinstance(report, dict) or report.get("schema_version") != "radar.si_charge_controls.v1"
            or any((report.get(k) is not False if v is False else report.get(k) != v) for k, v in FLAGS.items())
            or report.get("prior_threshold_report_sha256") != PRIOR_SHA
            or report.get("stopping_units") != "whole_ion_MeV_cm2_g"):
        raise ValueError("Charge report identity, flags, prior evidence or units changed.")
    for key in ("snapshot_before", "snapshot_after"):
        io.same(report[key], state, "charge implementation/native/production snapshot")
    io.same(report["atima14_availability"], data["features"], "unsupported atima14 policy")
    io.same(report["configurations"], expected_configurations(previous, False), "full config ledger")
    io.same(report["nonradiative_configurations"], expected_configurations(previous, True), "nonradiative config ledger")
    io.same(report["material"], previous["material"], "material identity")
    io.same(report["input_spectrum_sha256"], io.digest(io.encode(data["source"])), "source fingerprint")
    io.same(report["source_and_resource_sha256"], data["source_pins"], "source and data pins")
    if any(not isinstance(report.get(k), str) or not report[k].strip() for k in ("python", "backend_info_literal")):
        raise ValueError("Missing runtime or literal backend identity.")
    samples = report.get("native_samples")
    if (not isinstance(samples, list) or type(report.get("native_sample_count")) is not int
            or report["native_sample_count"] != len(samples) or not 18 <= len(samples) <= 512):
        raise ValueError("Missing or excessive native samples.")
    indexed: dict[tuple[str, float], dict[str, Any]] = {}
    for row in samples:
        if not isinstance(row, dict) or set(row) != {"variant", "energy_mev_per_source_a", "values"}:
            raise ValueError("Changed native sample fields.")
        e = _number(row["energy_mev_per_source_a"], "energy", positive=True)
        sample_key = row["variant"], e
        if not 400 <= e <= 1000 or sample_key in indexed:
            raise ValueError("Duplicate or out-of-domain native sample.")
        numeric_record(row["values"], sample_key[0], e, report["material"]["atomic_mass_u"])
        indexed[sample_key] = row["values"]
    if list(indexed) != sorted(indexed):
        raise ValueError("Native samples must retain canonical variant/energy ordering.")
    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) != 9:
        raise ValueError("Exactly nine fixed charge anchors required.")
    old = {r["energy_mev_per_source_a"]: r for r in previous["samples"]}
    for row, e in zip(rows, plan["fixed_anchor_energies"], strict=True):
        if (set(row) != {"energy_mev_per_source_a", "variants"} or row["energy_mev_per_source_a"] != e
                or set(row["variants"]) != set(VARIANTS)):
            raise ValueError("Changed fixed anchors or charge variants.")
        for variant in VARIANTS:
            io.same(row["variants"][variant], indexed[variant, e], "anchor/sample identity")
        baseline = row["variants"]["pierce_blann"]
        io.same(baseline["effective_charge"], old[e]["effective_charge_pierce_blann"], "retained baseline charge")
        for name in COMPONENTS:
            io.same(baseline[f"{name}_mev_cm2_g"], old[e][f"native_{name}_mev_cm2_g"], "retained baseline stopping")
    if set(report["roots"]) != set(VARIANTS) or set(report["local_descending_sample_checks"]) != set(VARIANTS):
        raise ValueError("Exactly two local crossing records are required.")
    for variant in VARIANTS:
        root = report["roots"][variant]
        bracket = previous["native_crossing"]["initial_bracket_mev_per_source_a"] if variant == "pierce_blann" else [400., 1000.]
        replay = prior.bisect_descending(lambda e: indexed[variant, e]["electronic_mev_cm2_g"]/1000, *bracket)
        io.same(root, replay, "offline bisection arithmetic replay")
        nodes = [bracket[0]+(bracket[1]-bracket[0])*i/32 for i in range(33)]
        values = [indexed[variant, e]["electronic_mev_cm2_g"]/1000 for e in nodes]
        if any(a <= b for a, b in zip(values, values[1:])):
            raise ValueError("Retained descending samples are not strictly descending.")
        io.same(report["local_descending_sample_checks"][variant], {"energy_mev_per_source_a": nodes,
            "electronic_let_mev_cm2_mg": values, "uniform_monotonicity_claim": False}, "finite local monotonicity check")
    io.same(report["roots"]["pierce_blann"], previous["native_crossing"], "baseline root identity")
    io.same(report["source_boundary_effect"], boundary_effect(data["source"], report["roots"]), "source-boundary effect replay")
    # This optional witness catches accidental q-squared treatment of all terms.
    if not all(isclose(r["variants"]["bare"]["nuclear_mev_cm2_g"], r["variants"]["pierce_blann"]["nuclear_mev_cm2_g"],
                       rel_tol=0, abs_tol=0) for r in rows):
        raise ValueError("Charge selection must not modify nuclear stopping.")


def run() -> dict[str, Any]:
    state, data = snapshot(), inputs()
    backend = native.load_backend()
    result = evaluate(backend, data)
    io.same(snapshot(), state, "unchanged current snapshot")
    for filename, sha in ((PRIOR_FILE, PRIOR_SHA), (prior.CONTROL_FILE, prior.CONTROL_SHA),
                          (prior.SOURCE_FILE, prior.SOURCE_SHA)):
        if native.sha256(ROOT / "outputs" / filename) != sha:
            raise ValueError("Pinned input report changed during calculation.")
    report = {"schema_version": "radar.si_charge_controls.v1", **FLAGS,
        "stopping_units": "whole_ion_MeV_cm2_g", "python": sys.version, "backend_info_literal": backend.catima_info(),
        "prior_threshold_report_sha256": PRIOR_SHA, "snapshot_before": state, "snapshot_after": state,
        "atima14_availability": data["features"], "source_and_resource_sha256": data["source_pins"],
        "input_spectrum_sha256": io.digest(io.encode(data["source"])), **result,
        "limitations": ["Bare Q=92 is a counterfactual charge prescription, not an uncertainty bound or selected model.",
            "The unavailable atima14 path is not called, simulated, replaced by Pierce-Blann, or assigned zero results.",
            "No isotope, material, energy, correction term, source or temporal basis is fitted or changed.",
            "Only a local descending threshold branch is tested; finite samples do not certify global monotonicity.",
            "No physical accuracy, normative readiness, Al transport, orbital, dose or SEE qualification."]}
    validate_report(report, data, state)
    return report


def read_verified(path: Path, sha: str) -> dict[str, Any]:
    report: dict[str, Any] = io.read_pinned(path, sha)
    validate_report(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    report = run()
    io.write_new(output, report)
    print({"sha256": native.sha256(output), "samples": report["native_sample_count"],
           "roots": {v: r["root_midpoint_mev_per_source_a"] for v, r in report["roots"].items()},
           "effect": report["source_boundary_effect"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
