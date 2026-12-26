"""Transfer the all-ion CATIMA subfloor path bounds to the finite OST-v4 spectra."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict
from functools import partial
from itertools import product
from math import fsum, isclose
from pathlib import Path
from typing import Any

from check_catima_al_floor import (
    BUNDLE_SHA, DEFAULT_INPUT, MATRIX_SHA, MISSING_GCR, MODES, ORBITS, SHIELDS, SOURCES, THRESHOLDS,
    _balance, _quantity, summarize_row,
)
from check_catima_he_floor_impact import (
    DEFAULT_BUNDLE, DEFAULT_MODEL as HE_MODEL, MODEL_SHA as HE_MODEL_SHA,
    _conditional_model, subfloor_band,
)
from radar.core.types import AssessmentMode, SpectrumOrdinateBasis
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.shielding.catima_dataset import load_catima_hze_dataset
from radar.shielding.catima_hze import _validate_source
from radar.validation.candidate_transport import _source_integral
from radar.validation.proton_grid_sources import (
    MAX_COMPRESSED_BYTES, MAX_DECODED_BYTES, _read_report, spectrum_from_json,
)
from radar.validation.source_grid_matrix import (
    SCHEMA, _assert_orbit_policy, _pins, _scenarios, preflight,
)
from radar.validation.stage4_spectra import build_stage4_reference_config

DEFAULT_MODEL = Path("outputs/validation/stage4_catima_all_subfloor_models_20261202a.json")
DEFAULT_HE = Path("outputs/validation/stage4_catima_he_floor_impact_20261202a.json")
HE_SHA = "1908ba2332ed02cd556ab377626d00f633963bec89a67c4f94be0900feec1f32"
MODEL_SHA = "b50b8bcc53e8594aebd9232fd55f807448fc6aef5c603cf3772ad73a25e2fdeb"
CUTS = (0, *THRESHOLDS)  # 0 = total exiting below the table floor
COMPONENTS = ("lower_g_cm2", "estimate_g_cm2", "upper_g_cm2")
Triple = tuple[float, float, float]
SEP = {2, *range(6, 29)}
GCR = set(range(2, 93))


def pinned(path: Path, sha: str, *, compressed: bool = False) -> dict[str, Any]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unmatched SHA-256: {path.name}")
    obj: dict[str, Any] = json.loads(gzip.decompress(data) if compressed else data)
    return obj


def paths(row: Mapping[str, Any]) -> dict[int, Triple]:
    raw = row["paths_by_let_threshold"]
    if set(raw) != {str(t) for t in CUTS}:
        raise ValueError("Incomplete threshold roster.")
    broad = _quantity(row["al_range_upper_g_cm2"])
    let_max = _quantity(row["si_let_upper_mev_cm2_mg"])
    values = {}
    for t in CUTS:
        a, b, c = (_quantity(raw[str(t)][k]) for k in COMPONENTS)
        if not (a <= b <= c <= broad) or (t and let_max < t and c != 0):
            raise ValueError("Invalid path enclosure or LET-threshold domain.")
        values[t] = a, b, c
    for prev, curr in zip(CUTS, CUTS[1:]):
        if any(v > u and not isclose(v, u, rel_tol=2e-13)
               for u, v in zip(values[prev], values[curr], strict=True)):
            raise ValueError("Paths for successively higher LET thresholds must be nested.")
    return values


def band(
    d: float, delta: float, inverse: Callable[[float], float],
    support: tuple[float, float], integrate: Callable[[float, float], float],
) -> float:
    """Direct integral on incoming energies with d-delta <= R*(E_in) < d."""
    _quantity(d)
    _quantity(delta)
    if d == 0 or delta == 0:
        return 0.
    rlo = max(0., d-delta)
    if rlo >= d:
        raise ValueError("Positive path band lost when subtracting coordinates.")
    e1, e2 = inverse(rlo), inverse(d)
    if e1 >= e2:
        raise ValueError("Inverse range collapsed a positive band.")
    lo, hi = max(support[0], e1), min(support[1], e2)
    return _quantity(integrate(lo, hi)) if lo < hi else 0.


def missing(c: Mapping[str, Any], zero: bool) -> None:
    if (c["missing_pair"] is not True or c["source"] != "gcr" or c["z"] not in MISSING_GCR
            or c["values"] is not None or not zero or c["source_integral"] != 0
            or c["source_exactly_zero_on_declared_grid"] is not True):
        raise ValueError("Missing ion cannot be dropped or replaced by zero.")


def check_mission(data: dict[str, Any]) -> None:
    """For a new calculation require the actual full-mission traces, never the old 16-day ones."""
    guards = data.get("gcr_lag_boundary_grid", False)
    if (data["schema_version"] != SCHEMA or data["status"] != "INCOMPLETE"
            or data["bundle_sha256"] != BUNDLE_SHA or data["time_multiplier"] != "none"
            or data["normative_export_allowed"] is not False
            or data["let_thresholds_mev_cm2_mg"] != list(THRESHOLDS)
            or tuple(s["scenario"] for s in data["scenarios"]) != ORBITS):
        raise ValueError("Expected the three unqualified Stage 4 mission scenarios.")
    plan = preflight(ORBITS, max_level=4, max_transport_cases=data["preflight"]["max_transport_cases"],
                     gcr_lag_boundary_grid=guards)
    if plan != data["preflight"]:
        raise ValueError("Wrong mission or source preflight.")
    if data["implementation_and_input_sha256"] != _pins():
        raise ValueError("Recompute the matrix with the current code and normative inputs.")
    for orbit, row, scenario in zip(data["scenarios"], plan["orbits"], _scenarios(ORBITS), strict=True):
        expected = build_stage4_reference_config(scenario, AssessmentMode.PEAK)
        if orbit["config"] != json.loads(json.dumps(asdict(expected))):
            raise ValueError("Wrong mission, orbit or methodology profile.")
        previous = None
        if [level["level"] for level in orbit["levels"]] != plan["levels"]:
            raise ValueError("Missing or repeated source refinement.")
        for level in orbit["levels"]:
            trace = level["orbit_operators"]
            _assert_orbit_policy(trace, row, previous)
            if any(t["model_version"] != MISSION_ACCESS_VERSION for t in trace.values()):
                raise ValueError("Expected mission access v3.")
            previous = trace
            for case in level["hze_cases"]:
                if not case["missing_pair"] and case.get("metadata_verified") is not True:
                    raise ValueError("Unverified transport metadata.")


def run(matrix: Path, bundle: Path, model: Path, he_report: Path, *,
        mission_sha256: str | None = None) -> dict[str, Any]:
    definitions = pinned(model, MODEL_SHA)
    if (definitions["schema"] != "radar.catima.all.subfloor_models.v1" or
            definitions["absolute_physical_range_bound_verified"] is not False or
            definitions["normative_export_allowed"] is not False or definitions["status"] != "INCOMPLETE"
            or definitions["bundle_sha256"] != BUNDLE_SHA):
        raise ValueError("Invalid scope of model evidence.")
    tables = load_catima_hze_dataset(bundle, expected_sha256=BUNDLE_SHA).tables_by_z
    ions = {r["z"]: r for r in definitions["rows"]}
    if (set(tables) != set(ions) or set(ions) != GCR - set(MISSING_GCR)
            or len(ions) != len(definitions["rows"])):
        raise ValueError("All 84 authenticated Al/Si pairs are required exactly once.")
    widths = {z: paths(r) for z, r in ions.items()}
    for z, table in tables.items():
        if ions[z]["mass_parameter_u"] != table.mass_parameter_u or table.al_energy[0] != .01:
            raise ValueError("Mismatch in literal mass parameter or 0.01 MeV/A floor.")
    if mission_sha256 is None:
        old = pinned(he_report, HE_SHA)
        he = {(r["orbit"], r["source"], r["mode"], r["shield_g_cm2"]): r for r in old["rows"]}
        r0 = old["r0_upper_g_cm2"]
        data = pinned(matrix, MATRIX_SHA, compressed=True)
        if (data["bundle_sha256"] != BUNDLE_SHA or data["time_multiplier"] != "none" or
                data["normative_export_allowed"] is not False or data["gcr_lag_boundary_grid"] is not True
                or data["preflight"]["levels"] != [1, 2, 4]):
            raise ValueError("Unexpected archived OST matrix.")
    else:
        data = _read_report(matrix, mission_sha256, MAX_COMPRESSED_BYTES, MAX_DECODED_BYTES)
        check_mission(data)
        r0 = _conditional_model(HE_MODEL)["al_rounded_upper_g_cm2"]
        he = {}
    individual: list[dict[str, Any]] = []
    aggregates: list[dict[str, Any]] = []
    inv_cache: dict[tuple[int, float], float] = {}

    def inv(z: int, r: float) -> float:
        if (z, r) not in inv_cache:
            inv_cache[z, r] = tables[z].energy_at_range(r)
        return inv_cache[z, r]

    for scenario in data["scenarios"]:
        orbit = scenario["scenario"]
        level, = (r for r in scenario["levels"] if r["level"] == 4)
        products = {p["key"]: p for p in level["on_orbit_sources"]}
        cases = {(c["key"], c["shield_g_cm2"]): c for c in level["hze_cases"]}
        if len(cases) != len(level["hze_cases"]) or len(cases) != (len(GCR)+len(SEP))*2*len(SHIELDS):
            raise ValueError("Missing or repeated source/ion/mode/shield ledger.")
        if len(products) != len(level["on_orbit_sources"]):
            raise ValueError("Repeated source identifier.")
        for src, mode in product(SOURCES, MODES):
            by_d: dict[float, list[dict[str, Any]]] = {d: [] for d in SHIELDS}
            for z in sorted(GCR if src == "gcr" else SEP):
                key = f"{src}:{mode}:{z}"
                raw = products[key]
                s = spectrum_from_json(raw["product"]["spectrum"])
                if (s.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE or s.bin_edges is not None
                        or s.source.value != src or s.assessment_mode is None or s.assessment_mode.value != mode
                        or s.location is None or s.location.value != "on_orbit" or s.species is None
                        or s.species.atomic_number != z or raw["integral_unit"] != MODES[mode]):
                    raise ValueError("Wrong incoming orbital measure.")
                support = (s.x[0], s.x[-1])
                integ = partial(_source_integral, s)
                incident = integ(*support)
                _balance(incident, raw["integral"])
                if z in tables:
                    tab = tables[z]
                    _validate_source(s, tab, ions[z]["mass_parameter_u"])
                    if not tab.al_energy[0] <= support[0] < support[1] <= tab.al_energy[-1]:
                        raise ValueError("Incoming source extends outside Al table.")
                for d in SHIELDS:
                    c = cases[key, d]
                    base = {"orbit": orbit, "source": src, "mode": mode, "z": z, "shield_g_cm2": d}
                    if (c["status"] != "INCOMPLETE" or c["integral_unit"] != MODES[mode]
                            or (c["source"], c["mode"], c["z"]) != (src, mode, z)):
                        raise ValueError("Incompatible retained case.")
                    if z not in tables:
                        missing(c, not any(s.y) and not incident)
                        individual.append({**base, "missing_pair": True, "source_integral": 0.,
                                           "subfloor_additions": None})
                        continue
                    if (c["missing_pair"] or c["dataset_ref"] != tables[z].dataset_ref
                            or c["source_mass_parameter_u"] != ions[z]["mass_parameter_u"]):
                        raise ValueError("Unexpected stopping data or inferred isotope mass.")
                    v = c["values"]
                    _balance(incident, v["source_integral"])
                    ceiling_energy = min(support[1], max(support[0], inv(z, d)))
                    u = integ(support[0], ceiling_energy)
                    _balance(u, v["unresolved_low_residual_integral"])
                    _balance(fsum((u, v["supported_exit_integral"])), incident)
                    if d == 0 and (u != 0 or c["zero_energy_identity"] is not True):
                        raise ValueError("Zero shielding changed the source.")
                    # Several thresholds are impossible; integrate each distinct path only once.
                    apply_band = partial(band, inverse=partial(inv, z), support=support, integrate=integ)
                    distinct = {delta for triple in widths[z].values() for delta in triple}
                    lookup = {delta: apply_band(d, delta) for delta in distinct}
                    additions = {str(t): [lookup[a] for a in triple] for t, triple in widths[z].items()}
                    largest = additions["0"][-1]
                    if largest > u and not isclose(largest, u, rel_tol=2e-13):
                        raise ValueError("Exiting band exceeds entire unresolved incident measure.")
                    if z == 2:
                        if mission_sha256 is None:
                            h = he[orbit, src, mode, d]
                            he_u, he_upper = h["he_unresolved"], h["conditional_subfloor_exit_upper"]
                        else:
                            # The He material bound is invariant; its incident spectrum is not.
                            he_u, _, he_upper = subfloor_band(
                                d, r0, *support, tables[z].energy_at_range, integ,
                            )
                        _balance(u, he_u)
                        _balance(apply_band(d, r0), he_upper)
                        if largest > he_upper * (1+2e-13) or additions["1"][-1]:
                            raise ValueError("Refinement contradicts independent He bounds.")
                    individual.append({**base, "missing_pair": False, "source_integral": incident,
                                       "supported_exit": v["supported_exit_integral"], "unresolved": u,
                                       "subfloor_additions": additions})
                    by_d[d].append({"additional": additions, "known": v, "z": z})
            for d, group in by_d.items():
                retained, = (a for a in level["hze_aggregates"]
                             if (a["source"], a["mode"], a["shield_g_cm2"]) == (src, mode, d))
                ref = summarize_row(orbit, retained)
                _balance(fsum(r["known"]["source_integral"] for r in group), ref["input"])
                _balance(fsum(r["known"]["unresolved_low_residual_integral"] for r in group), ref["unresolved"])
                counts = {}
                for t in CUTS:
                    known = (ref["supported_let_ge_threshold"][str(t)] if t else ref["supported_exit_ge_floor"])
                    field = f"let_ge_{t}" if t else "supported_exit_integral"
                    _balance(fsum(r["known"][field] for r in group), known)
                    lo, est, hi = (fsum(r["additional"][str(t)][i] for r in group) for i in range(3))
                    if not 0 <= lo <= est <= hi:
                        raise ValueError("Oriented transport number interval cannot invert.")
                    counts[str(t)] = {"known": known, "added_lower": lo, "added_estimate": est,
                                      "added_upper": hi, "added_upper_over_input": hi/ref["input"],
                                      "added_upper_over_known": hi/known if known > 0 else None}
                aggregates.append({"orbit": orbit, "source": src, "mode": mode, "shield_g_cm2": d,
                                   "integral_unit": MODES[mode], "input": ref["input"], "unresolved": ref["unresolved"],
                                   "counts_by_threshold": counts})
    keys = {(r["orbit"],r["source"],r["mode"],r["shield_g_cm2"]) for r in aggregates}
    if len(aggregates) != len(keys) or keys != set(product(ORBITS, SOURCES, MODES, SHIELDS)):
        raise ValueError("Incomplete matrix.")
    reference = ({"previous_he_sha256": HE_SHA} if mission_sha256 is None else
                 {"he_material_model_sha256": HE_MODEL_SHA, "he_recomputed_on_mission": True})
    return {"schema": "radar.catima.all.subfloor_impact.v1", "matrix_sha256": mission_sha256 or MATRIX_SHA,
            "bundle_sha256": BUNDLE_SHA, "models_sha256": MODEL_SHA, **reference,
            "scope": "Conditional CATIMA stopping to rest for finite on-orbit primary GCR and SEP only;"
                     " zero threshold = total subfloor exit, other thresholds = electronic LET in Si (MeV cm2/mg)."
                     " Triples = lower, estimate, upper. Bounds from same ion are nested, not additive."
                     " No reaction, straggling, fragment production, upstream tails or physical qualification.",
            "status": "INCOMPLETE", "normative_export_allowed": False,
            "individual": individual, "aggregates": aggregates}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--mission-sha256", help="Use a pinned full-mission v3 matrix and recompute He.")
    p.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    p.add_argument("--model-report", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--he-report", type=Path, default=DEFAULT_HE)
    p.add_argument("--output", type=Path, required=True, help="New compact JSON, never overwrites.")
    a = p.parse_args()
    if a.mission_sha256 is not None and a.he_report != DEFAULT_HE:
        p.error("Archived He spectra cannot be used with a new mission matrix.")
    report = run(a.matrix, a.bundle, a.model_report, a.he_report, mission_sha256=a.mission_sha256)
    with a.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
