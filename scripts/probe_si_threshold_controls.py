"""Bounded U/Si threshold probe: native evaluation versus retained interpolation.

Run with the already pinned CPython 3.12 backend and -B. No new SRIM run,
production replacement, model splice, refit, or physical qualification occurs.
The optional-looking ablation is a fixed nine-point counterfactual, not a model.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections.abc import Callable, Sequence
from math import fsum, isfinite
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(folder))
import build_paired_stopping_controls as paired  # noqa: E402
import compare_srim_source_overlap as io  # noqa: E402
import generate_catima_candidate as native  # noqa: E402
import run_srim_hze_products as sources  # noqa: E402
from generate_astar_helium_controls import _configuration_values, _elemental_i_values, _number  # noqa: E402
from generate_iaea_stopping_controls import _material_values  # noqa: E402

CONTROL_FILE = "paired_stopping_controls_20261109.json"
CONTROL_SHA = "82cfa0d857020bc30f10971b5b18de97e47f71b75419085add85241c54f4de22"
SOURCE_FILE = "paired_impact_base_20261109.json"
SOURCE_SHA = "390b4b3d4810970f101d0b9a31d9a68caf5a7db08e0d6b5998c3426ee1c0a000"
THRESHOLD = 17.5  # electronic whole-ion MeV cm2/mg
FIXED = (400., 500., 600., 700., 800., 900., 1000.)
FLAGS = {"status": "INCOMPLETE", "normative_export_allowed": False,
         "production_tables_replaced": False, "table_splicing_performed": False,
         "physical_accuracy_verified": False, "global_threshold_topology_verified": False,
         "source_grid_refined": False, "dose_or_see_calculated": False}


def curve(x: Sequence[float], y: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if (len(x) < 2 or len(x) != len(y)
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) for v in (*x, *y))
            or any(v <= 0 for v in x) or any(v < 0 for v in y)
            or any(a >= b for a, b in zip(x, x[1:]))):
        raise ValueError("Finite increasing positive energies and nonnegative values are required.")
    return tuple(float(v) for v in x), tuple(float(v) for v in y)


def interpolate(x: Sequence[float], y: Sequence[float], e: float) -> float:
    if isinstance(e, bool) or not isfinite(e) or not x[0] <= e <= x[-1]:
        raise ValueError("Interpolation outside retained energy support is forbidden.")
    if e == x[-1]:
        return y[-1]
    i = bisect_right(x, e)-1
    return y[i] + (y[i+1]-y[i])*(e-x[i])/(x[i+1]-x[i])


def linear_crossings(x: Sequence[float], y: Sequence[float], threshold: float) -> list[dict[str, Any]]:
    x, y = curve(x, y)
    if isinstance(threshold, bool) or not isfinite(threshold) or threshold <= 0:
        raise ValueError("Positive finite threshold required.")
    result = []
    for i, (a, b) in enumerate(zip(y, y[1:])):
        if a == threshold or b == threshold:
            raise ValueError("This bounded probe excludes exact-node and plateau threshold topology.")
        if (a-threshold)*(b-threshold) < 0:
            root = x[i] + (threshold-a)*(x[i+1]-x[i])/(b-a)
            result.append({"root_mev_per_source_a": root,
                "bracket_mev_per_source_a": [x[i], x[i+1]],
                "bracket_let_mev_cm2_mg": [a, b], "lower_row_index": i,
                "direction": "descending" if b < a else "ascending"})
    return result


def source_integral(x: Sequence[float], y: Sequence[float], low: float, high: float) -> float:
    """Integrate the retained POINT_SAMPLE source, without additional time factors."""
    x, y = curve(x, y)
    if (isinstance(low, bool) or isinstance(high, bool) or not isfinite(low) or not isfinite(high)
            or not x[0] <= low <= high <= x[-1]):
        raise ValueError("The complete integration interval must be inside source support.")
    points = [low, *(e for e in x if low < e < high), high]
    return fsum((b-a)*(interpolate(x, y, a)+interpolate(x, y, b))/2 for a, b in zip(points, points[1:]))


def signed_interval(x: Sequence[float], y: Sequence[float], a: float, b: float) -> float:
    return source_integral(x, y, a, b) if a <= b else -source_integral(x, y, b, a)


def bisect_descending(function: Callable[[float], float], low: float, high: float,
                      threshold: float = THRESHOLD, *, tolerance: float = 1e-8,
                      max_iterations: int = 64) -> dict[str, Any]:
    """Bracket a local crossing; sign preservation is not a global monotonicity proof."""
    if (any(isinstance(v, bool) or not isfinite(v) for v in (low, high, threshold, tolerance))
            or not 0 < low < high or threshold <= 0 or tolerance <= 0
            or type(max_iterations) is not int or not 1 <= max_iterations <= 64):
        raise ValueError("Invalid bounded bisection settings.")
    def value(e: float) -> float:
        return _number(function(e), "native LET", positive=True)
    a, b = value(low), value(high)
    if not a > threshold > b:
        raise ValueError("The native evaluation must strictly bracket a descending threshold.")
    initial = [low, high]
    count = 0
    exact = None
    while high-low > tolerance and count < max_iterations:
        mid = low+(high-low)/2
        if not low < mid < high:
            raise ValueError("Binary64 bisection cannot refine the retained bracket.")
        v = value(mid)
        count += 1
        if v == threshold:
            exact = mid
            low, high, a, b = mid, mid, v, v
            break
        if v > threshold:
            low, a = mid, v
        else:
            high, b = mid, v
    if high-low > tolerance:
        raise ValueError("Bisection exhausted its declared work bound.")
    return {"initial_bracket_mev_per_source_a": initial,
            "final_bracket_mev_per_source_a": [low, high],
            "final_bracket_let_mev_cm2_mg": [a, b],
            "root_midpoint_mev_per_source_a": low+(high-low)/2,
            "bracket_width_mev_per_source_a": high-low, "iterations": count,
            "exact_binary64_equality": exact is not None, "energy_tolerance_mev_per_source_a": tolerance,
            "max_iterations": max_iterations, "global_monotonicity_claim": False}


def make_plan(controls: dict[str, Any]) -> dict[str, Any]:
    rows = [r for r in controls["rows"] if r["z"] == 92 and r["material_z"] == 14 and r["region"] == "common"]
    if len(rows) != 147 or any(r["mass_parameter_u_decimal"] != "238" for r in rows):
        raise ValueError("Expected the retained 147-point U238/Si common grid.")
    x, srim = curve([r["energy_mev_per_nucleon"] for r in rows],
                    [r["srim_electronic_mev_cm2_g"]/1000 for r in rows])
    _, catima = curve(x, [r["catima_electronic_mev_cm2_g"]/1000 for r in rows])
    crossings = {k: linear_crossings(x, vals, THRESHOLD) for k, vals in (("srim", srim), ("catima", catima))}
    for roots in crossings.values():
        if (len(roots) != 2 or [r["direction"] for r in roots] != ["ascending", "descending"]
                or not roots[0]["root_mev_per_source_a"] < 1
                or not 400 < roots[1]["root_mev_per_source_a"] < 1000):
            raise ValueError("The retained two-crossing topology or local energy window changed.")
    fixed = tuple(sorted((*FIXED, *(r[1]["root_mev_per_source_a"] for r in crossings.values()))))
    energies: set[float] = set(fixed)
    cells = []
    for i, (lo, hi) in enumerate(zip(x, x[1:])):
        if hi <= 400 or lo >= 1000:
            continue
        interior = [lo+(hi-lo)*q for q in (.25, .5, .75)]
        energies.update((lo, hi, *interior))
        cells.append({"lower_row_index": i, "bracket_mev_per_source_a": [lo, hi],
                      "interior_mev_per_source_a": interior})
    if not all(350 < e < 1100 for e in energies):
        raise ValueError("The registered threshold probe escaped its bounded energy window.")
    return {"z": 92, "mass_parameter_u_decimal": "238", "material_z": 14,
            "electronic_let_threshold_mev_cm2_mg": THRESHOLD,
            "rows": rows, "energy": x, "srim_electronic_let": srim, "catima_electronic_let": catima,
            "linear_crossings": crossings, "fixed_anchor_energies": fixed,
            "interpolation_cells": cells, "sample_energies": tuple(sorted(energies))}


def read_source(report: dict[str, Any], source_pins: dict[str, str]) -> dict[str, Any]:
    if (report.get("schema_version") != "radar.paired_protected_external_spectra.v1"
            or report.get("source_refinement") != 1 or report.get("controls_sha256") != CONTROL_SHA
            or report.get("status") != "INCOMPLETE" or report.get("normative_export_allowed") is not False):
        raise ValueError("Unexpected pinned source report contract.")
    io.same(report["production_and_source_sha256"], source_pins, "current source/production hashes")
    found = [s for s in report["input_spectra"] if s["source"] == "gcr" and s["assessment_mode"] == "cumulative"
             and s["species"]["atomic_number"] == 92]
    if len(found) != 1:
        raise ValueError("Exactly one original cumulative GCR U spectrum is required.")
    s: dict[str, Any] = found[0]
    expected = {"particle": "hze", "quantity": "differential_fluence", "ordinate_basis": "point_sample",
                "angular_basis": "omnidirectional_4pi", "temporal_basis": "mission_total",
                "axis_kind": "kinetic_energy_per_nucleon", "bin_edges": None,
                "x_unit": "MeV/nucleon", "y_unit": "cm^-2 (MeV/nucleon)^-1",
                "mission_duration_s": 157788000.0, "location": "outside_magnetosphere", "shielding": None}
    for key, value in expected.items():
        io.same(s[key], value, f"original source contract {key}")
    io.same(s["species"], {"atomic_number": 92, "is_aggregate": False, "mass_number": 238, "symbol": "U"}, "source ion")
    x, _ = curve(s["x"], s["y"])
    if len(x) != 81 or x[0] != 1 or x[-1] != 79432.82347242821:
        raise ValueError("Original finite OST source grid changed.")
    return s


def snapshot() -> dict[str, Any]:
    state = paired.snapshot()
    state["implementation_sha256"].update({p: native.sha256(ROOT / p) for p in
        ("scripts/probe_si_threshold_controls.py", "scripts/run_srim_hze_products.py")})
    return state


def evaluate(backend: Any, plan: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    configs = [native.configuration(backend), native.configuration(backend, no_radiative=True)]
    cfg = [_configuration_values(c, nonradiative=bool(i)) for i, c in enumerate(configs)]
    disabled = native.configuration(backend)
    disabled.corrections = 2  # pinned config.h no_lindhard; only this bit differs
    disabled_cfg = dict(disabled.get())
    io.same(disabled_cfg, {**cfg[0], "corrections": 2}, "isolated no_lindhard counterfactual")
    material = backend.get_material(14)
    metadata = _material_values(material, 14, _elemental_i_values()[14])
    projectile = backend.Projectile(238., 92, 92)
    cache: dict[float, dict[str, Any]] = {}
    native_by_energy = {r["energy_mev_per_nucleon"]: r for r in plan["rows"]}
    x, srim, catima = plan["energy"], plan["srim_electronic_let"], plan["catima_electronic_let"]

    def sample(e: float) -> dict[str, Any]:
        if e in cache:
            return cache[e]
        if not 350 < e < 1100 or len(cache) >= 256:
            raise ValueError("Native threshold-control work or energy bound exceeded.")
        projectile.T(e)
        total, nonrad = [_number(backend.dedx(projectile, material, c), "native stopping", positive=True) for c in configs]
        nuclear = native.nuclear_stopping(92, 238., 14, metadata["atomic_mass_u"], e)
        electronic, radiative = _number(nonrad-nuclear, "electronic", positive=True), total-nonrad
        if radiative != 0:
            raise ValueError("Radiative stopping must vanish in the registered sub-GeV region.")
        q = _number(backend.z_effective(projectile, material.get_element(0), configs[0]), "effective charge", positive=True)
        if q > 92:
            raise ValueError("Native effective charge exceeds projectile atomic number.")
        vals = dict(zip(paired.COMPONENTS, (total, nonrad, electronic, nuclear, radiative), strict=True))
        reference = native_by_energy.get(e)
        if reference is not None:
            for name, value in vals.items():
                io.same(value, reference[f"catima_{name}_mev_cm2_g"], "identical retained CATIMA node")
        linear = interpolate(x, catima, e)
        row = {"energy_mev_per_source_a": e, "energy_binary64_hex": e.hex(),
               **{f"native_{k}_mev_cm2_g": v for k, v in vals.items()},
               "effective_charge_pierce_blann": q, "charge_from_native_api": True,
               "srim_linear_electronic_let_mev_cm2_mg": interpolate(x, srim, e),
               "catima_linear_electronic_let_mev_cm2_mg": linear,
               "catima_native_electronic_let_mev_cm2_mg": electronic/1000,
               "linear_minus_native_percent_of_native": 100*(linear/(electronic/1000)-1),
               "retained_native_row_index": reference["native_row_index"] if reference else None}
        cache[e] = row
        return row

    for energy in plan["sample_energies"]:
        sample(energy)
    bracket = plan["linear_crossings"]["catima"][1]["bracket_mev_per_source_a"]
    local = [sample(bracket[0]+(bracket[1]-bracket[0])*i/32)["catima_native_electronic_let_mev_cm2_mg"] for i in range(33)]
    if any(a <= b for a, b in zip(local, local[1:])):
        raise ValueError("The 33-node native local descending check failed; no bracket simplification allowed.")
    root = bisect_descending(lambda e: sample(e)["catima_native_electronic_let_mev_cm2_mg"], *bracket)
    ablation = []
    for energy in plan["fixed_anchor_energies"]:
        baseline = sample(energy)
        projectile.T(energy)
        total = _number(backend.dedx(projectile, material, disabled), "LS-disabled total", positive=True)
        electron = _number(total-baseline["native_nuclear_mev_cm2_g"], "LS-disabled electronic", positive=True)
        baseline_e = baseline["native_electronic_mev_cm2_g"]
        legacy = baseline["srim_linear_electronic_let_mev_cm2_mg"]
        ablation.append({"energy_mev_per_source_a": energy, "configuration_corrections": 2,
            "electronic_let_mev_cm2_mg": electron/1000,
            "full_minus_disabled_let_mev_cm2_mg": (baseline_e-electron)/1000,
            "full_minus_disabled_percent_of_full": 100*(baseline_e-electron)/baseline_e,
            "disabled_minus_srim_linear_percent_of_srim": 100*((electron/1000)/legacy-1),
            "counterfactual_only": True})
    io.same([_configuration_values(c, nonradiative=bool(i)) for i, c in enumerate(configs)], cfg, "unchanged native configs")
    io.same(dict(disabled.get()), disabled_cfg, "unchanged ablation config")
    io.same(_material_values(material, 14, _elemental_i_values()[14]), metadata, "unchanged Si material")
    sx, sy = source["x"], source["y"]
    ss = plan["linear_crossings"]["srim"][1]["root_mev_per_source_a"]
    cc = plan["linear_crossings"]["catima"][1]["root_mev_per_source_a"]
    exact = root["root_midpoint_mev_per_source_a"]
    full = source_integral(sx, sy, sx[0], sx[-1])
    model_delta = signed_interval(sx, sy, ss, cc)
    correction = signed_interval(sx, sy, cc, exact)
    return {"backend_configuration": cfg[0], "nonradiative_configuration": cfg[1],
        "no_lindhard_counterfactual_configuration": disabled_cfg, "material": metadata,
        "native_local_monotonicity_check_nodes": 33, "native_crossing": root,
        "samples": [cache[e] for e in sorted(cache)], "native_sample_count": len(cache),
        "fixed_no_lindhard_counterfactual": ablation,
        "sampled_max_abs_linear_native_percent": max(abs(r["linear_minus_native_percent_of_native"]) for r in cache.values()),
        "source_boundary_effect": {"scope": "descending boundary only; original finite linear source, no new global native LET spectrum",
            "integral_unit": "cm^-2 over five-year mission", "full_incoming_u_fluence": full,
            "srim_linear_boundary": ss, "catima_linear_boundary": cc, "catima_native_boundary": exact,
            "linear_intermodel_difference": model_delta,
            "native_minus_linear_boundary_contribution": correction,
            "native_minus_srim_boundary_contribution": signed_interval(sx, sy, ss, exact),
            "native_minus_linear_percent_of_full_u": 100*correction/full,
            "native_minus_srim_percent_of_full_u": 100*signed_interval(sx, sy, ss, exact)/full,
            "native_minus_linear_percent_of_original_model_difference": 100*correction/model_delta,
            "native_root_bracket_source_contribution_width": source_integral(sx, sy, *root["final_bracket_mev_per_source_a"])}}


def run() -> dict[str, Any]:
    state, source_pins = snapshot(), sources._code_pins()
    controls = paired.read_verified(ROOT / "outputs" / CONTROL_FILE, CONTROL_SHA)
    archive = io.read_pinned(ROOT / "outputs" / SOURCE_FILE, SOURCE_SHA)
    source = read_source(archive, source_pins)
    plan = make_plan(controls)
    backend = native.load_backend()
    result = evaluate(backend, plan, source)
    io.same(snapshot(), state, "implementation/native/production snapshot after calculation")
    io.same(sources._code_pins(), source_pins, "source implementation after calculation")
    for filename, sha in ((CONTROL_FILE, CONTROL_SHA), (SOURCE_FILE, SOURCE_SHA)):
        if native.sha256(ROOT / "outputs" / filename) != sha:
            raise ValueError("Pinned input changed during calculation.")
    return {"schema_version": "radar.si_threshold_controls.v1", **FLAGS,
        "python": sys.version, "backend_info_literal": backend.catima_info(),
        "snapshot_before": state, "snapshot_after": state, "source_and_resource_sha256": source_pins,
        "input_sha256": {CONTROL_FILE: CONTROL_SHA, SOURCE_FILE: SOURCE_SHA},
        "input_spectrum_sha256": io.digest(io.encode(source)), "input_spectrum": source,
        "plan": plan, **result,
        "limitations": ["Numerical interpolation sensitivity, not physical accuracy or qualification of either model.",
            "Original source is unchanged POINT_SAMPLE mission fluence; no extra duration or angular factor.",
            "Native bisection covers one local descending crossing, not all native LET preimages.",
            "Quarter-cell samples and 33 bracket nodes are finite witnesses, not uniform interpolation or topology bounds.",
            "No-lindhard=2 disables one pinned code term; it is not SRIM, a fitted model, or a proposed production choice.",
            "Electronic LET excludes nuclear and radiative stopping; raw stopping is whole-ion MeV cm2/g.",
            "No claim about Al transport, shielding, high-energy tails, orbit, fragmentation, dose or SEE."]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    report = run()
    io.write_new(output, report)
    print({"sha256": native.sha256(output), "samples": report["native_sample_count"],
           "root": report["native_crossing"]["root_midpoint_mev_per_source_a"],
           "effect": report["source_boundary_effect"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
