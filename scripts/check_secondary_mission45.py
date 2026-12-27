"""Stage 4.5: isolated GCR input-grid sensitivity of secondary protons at 1 g/cm² Al."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
from typing import Any

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.core.products import SpectrumProduct
from radar.core.types import AssessmentMode, RadiationProductKind
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.geomagnetic.ost_penetration import OST_GEOMAGNETIC_PENETRATION_MODEL
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import (
    PROTON_AL_RANGE_RESOURCE, P_AL27_MF3_XS_RESOURCE,
    P_AL27_MF6_PROTON_PDF_RESOURCE, P_AL27_MF6_PROTON_YIELD_RESOURCE,
)
from radar.validation import proton_grid_sources as saved
from radar.validation import source_grid_matrix as matrix
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS, build_stage4_reference_config
from scripts import stage4_secondary_batch_operator as batch
from scripts.stage4_secondary_batch_inputs import validate

Row = dict[str, Any]
AL = 1.0
POLICIES = ("native_centres", "centres_clipped_at_source_endpoints")
RESOURCES = (PROTON_AL_RANGE_RESOURCE, P_AL27_MF3_XS_RESOURCE,
             P_AL27_MF6_PROTON_YIELD_RESOURCE, P_AL27_MF6_PROTON_PDF_RESOURCE)
CATIMA_AL = "0783f1091b05c8a98465fbba591a912702ac69e1541cf0e5ab3570f99b36ac7c"


def _product(record: Row, mode: AssessmentMode, level: int, guarded: bool, operator: Row) -> SpectrumProduct:
    raw = record["product"]
    kind = RadiationProductKind(raw["kind"])
    s = saved.spectrum_from_json(raw["spectrum"])
    validate(s, "gcr", mode.value, kind.value, current_gcr=True)
    product = SpectrumProduct(kind, s, raw["label"])
    steps = s.transformation_chain
    names = ("gcr_source_spectrum",) + ((matrix.GCR_LAG_GRID_STEP,) if guarded else ())
    if (tuple(t.name for t in steps) != names + ("mission_products", "geomagnetic_penetration")
            or s.model_reference is None or s.model_reference.version != OST_GCR_SOURCE_VERSION
            or steps[0].version != OST_GCR_SOURCE_VERSION
            or dict(steps[0].parameters).get("component") != "total"
            or dict(steps[-2].parameters).get("aggregation") != kind.value
            or dict(steps[-2].parameters).get("time_bin_count") != "60"
            or product.production_contract_violations() != (
                "incomplete spectra cannot be released as production results",)
            or not s.incomplete_reasons
            or record["integral_unit"] != ("cm^-2 s^-1" if mode is AssessmentMode.PEAK else "cm^-2")
            or not isclose(record["integral"], matrix._integral(product), rel_tol=2e-13)):
        raise ValueError("Invalid GCR spectrum, mode, integral or mission provenance.")
    meta = dict(steps[-1].parameters)
    trace = [[k.removeprefix("operator_"), v] for k, v in steps[-1].parameters
             if k.startswith("operator_")]
    if (steps[-1].version != MISSION_ACCESS_VERSION or operator["model_version"] != MISSION_ACCESS_VERSION
            or operator["model"] != OST_GEOMAGNETIC_PENETRATION_MODEL
            or meta.get("penetration_model") != operator["model"] or meta.get("time_multiplier") != "none"
            or meta.get("kp") != "3" or meta.get("particle") != "proton"
            or meta.get("source_statistic_application") != (
                "source_maximum_not_instantaneous_orbit_maximum" if mode is AssessmentMode.PEAK else
                "mission_fluence_no_time_rescaling")
            or operator["parameters"] != trace):
        raise ValueError("Inconsistent full-mission orbit traces.")
    if guarded:
        saved._guard_info(s, level)
    elif s.x != matrix.refine_grid(OUT, level):
        raise ValueError("Not the declared base source grid.")
    return product


def _extract(data: Row, guarded: bool, pins: dict[str, str]) -> list[Row]:
    plan = data["preflight"]
    expected = matrix.preflight(max_level=4, max_transport_cases=plan["max_transport_cases"],
                                gcr_lag_boundary_grid=guarded)
    if (data["schema_version"] != matrix.SCHEMA or plan != expected
            or data.get("gcr_lag_boundary_grid", False) is not guarded
            or guarded and data.get("gcr_lag_grid_policy") != matrix.GCR_LAG_GRID_POLICY
            or data["implementation_and_input_sha256"] != pins
            or data["time_multiplier"] != "none" or data["orbit_policy_held_fixed"] is not True
            or any(data[k] != v for k, v in matrix._FLAGS.items())):
        raise ValueError("Expected the pinned current full-mission matrix and selected grid policy.")
    cases = data["scenarios"]
    if [c["scenario"] for c in cases] != expected["scenario_names"]:
        raise ValueError("Expected all three reference orbits exactly once.")
    rows = []
    for case, scenario, window in zip(cases, STAGE4_REFERENCE_SCENARIOS, expected["orbits"], strict=True):
        cfg = build_stage4_reference_config(scenario, AssessmentMode.PEAK)
        if (case["config"] != json.loads(json.dumps(asdict(cfg)))
                or [lv["level"] for lv in case["levels"]] != [1, 2, 4]):
            raise ValueError("Unexpected orbit, mission or levels.")
        previous = None
        for lv in case["levels"][1:]:
            n = lv["level"]
            matrix._assert_orbit_policy(lv["orbit_operators"], window, None)
            operator = lv["orbit_operators"]["gcr"]
            products = []
            for mode in AssessmentMode:
                entry, = (r for r in lv["on_orbit_sources"] if r["key"] == f"gcr:{mode.value}:1")
                p = _product(entry, mode, n, guarded, operator)
                products.append(p)
                s = p.spectrum
                rows.append(dict(orbit=scenario.name, level=n, source="gcr", mode=mode.value,
                                 x=s.x, y=s.y, nodes=len(s.x), xy_sha256=batch.digest((s.x, s.y)),
                                 incident_unit=s.y_unit.value, time_factor="none"))
            if previous is not None:
                matrix.nesting_check(previous, tuple(products), orbital=True, gcr_lag_boundary_grid=guarded,
                                     previous_level=2, refined_level=4)
            previous = tuple(products)
    if len({r["x"] for r in rows}) != 2 or max(r["nodes"] for r in rows) > 640:
        raise ValueError("Expected one shared grid per level and at most 640 response nodes.")
    return rows


def _measures(rows: list[Row]) -> list[Row]:
    """Two endpoint conventions at the same nodes, sharing each particle response."""
    out = []
    for row in rows:
        xs = row["x"]
        edges = log_bin_edges_from_centers(xs)
        if any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError("Degenerate incident cell.")
        y = list(row["y"])
        # batch.prepare multiplies by the full cell width. Rescale just those
        # two weights, not the measured input or the energy of the response.
        y[0] *= (edges[1] - xs[0]) / (edges[1] - edges[0])
        y[-1] *= (xs[-1] - edges[-2]) / (edges[-1] - edges[-2])
        out.append(dict(row, measure=POLICIES[0], window_mev=(edges[0], edges[-1])))
        out.append(dict(row, measure=POLICIES[1], window_mev=(xs[0], xs[-1]), y=tuple(y)))
    return out


def _comparison(a: Row, b: Row) -> Row:
    delta = batch.compare(a, b)
    x, y = fsum(a["counts"]), fsum(b["counts"])
    if (x != a["integral"] or y != b["integral"]
            or a["edges_mev"] != log_bin_edges_from_centers(OUT)
            or (a["measure"] == POLICIES[1] and a["window_mev"] != b["window_mev"])):
        raise ValueError("Inconsistent totals or comparison interval.")
    failures = []
    for i, (u, v) in enumerate(zip(a["counts"], b["counts"], strict=True)):
        if u == v or (v > 0 and abs(u-v)/v < 0.01):
            continue
        failures.append(dict(bin_mev=a["edges_mev"][i:i+2], coarse=u, fine=v,
                             absolute_count_change=abs(u-v),
                             percent=100*abs(u-v)/v if v else None,
                             signed_percent_of_integral=100*(u-v)/y if y else None))
    return dict(orbit=a["orbit"], mode=a["mode"], measure=a["measure"], unit=a["unit"],
                coarse=x, fine=y, absolute_change=abs(x-y),
                integral_percent=100*abs(x-y)/y if y else None,
                status="UNSCORED" if x == y == 0 else
                       "PASSED" if y and abs(x-y)/y < .01 else "FAILED",
                failed_bins=failures, **delta)


def build_report(path: Path, sha256: str, grid: str, *, preflight: bool = False) -> Row:
    if grid not in ("base", "guards") or type(preflight) is not bool:
        raise ValueError("Select base or guards with an explicit run policy.")
    pins = matrix._pins()
    tables = {name: pins["src/radar/data/normative/" + name] for name in RESOURCES}
    if tables[PROTON_AL_RANGE_RESOURCE] != CATIMA_AL:
        raise ValueError("Expected Stage 4 CATIMA Al proton range.")
    report = saved._read_report(path, sha256, saved.MAX_COMPRESSED_BYTES, saved.MAX_DECODED_BYTES)
    try:
        rows = _extract(report, grid == "guards", pins)
    except (TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed source matrix.") from exc
    del report
    job = batch.job(_measures(rows), AL, preflight=preflight)
    if pins != matrix._pins():
        raise ValueError("Input data or implementation changed during transport.")
    results: list[Row] = []
    if not preflight:
        indexed = {(r["orbit"], r["mode"], r["measure"], r["level"]): r for r in job["rows"]}
        if len(indexed) != len(job["rows"]) or len(indexed) != 24:
            raise ValueError("Incomplete or duplicated proton matrix.")
        for scenario in STAGE4_REFERENCE_SCENARIOS:
            for mode in AssessmentMode:
                for measure in POLICIES:
                    results.append(_comparison(
                        indexed[scenario.name, mode.value, measure, 2],
                        indexed[scenario.name, mode.value, measure, 4],
                    ))
    return dict(
        schema="radar.stage4.secondary_mission.v1", status="INCOMPLETE", preflight=preflight,
        normative_export_allowed=False, physical_accuracy_verified=False, matrix_sha256=sha256,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        batch_sha256=hashlib.sha256(Path(batch.__file__).read_bytes()).hexdigest(),
        tables_sha256=tables, source=OST_GCR_SOURCE_VERSION, access=MISSION_ACCESS_VERSION,
        mission_seconds=157788000, time_multiplier="none", grid=grid, source_levels=[2, 4],
        exit_bins=81, depth_steps=24, survival_steps=64, reaction_maximum_mev=200,
        scope="GCR secondary protons only; one generation, no CM-to-LAB. Native centre weights "
              "versus same weights clipped at first/last node. xy_sha256 pins original x,y. "
              "Compare levels within each measure; only clipped fixes both incident endpoints. "
              "No test of depth, exit bins or intrinsic incident quadrature accuracy.",
        job=job, comparisons=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matrix", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--grid", choices=("base", "guards"), required=True)
    cli.add_argument("--preflight", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new report path.")
    result = build_report(args.matrix, args.sha256, args.grid, preflight=args.preflight)
    write_new_json_report(args.output, result)
    print("Distinct responses:", result["job"]["planned_distinct_responses"])
    if args.preflight:
        print("Estimated serial seconds (not a bound):", result["job"]["estimated_serial_s_not_bound"])
    for row in result["comparisons"]:
        print(row["orbit"], row["mode"], row["measure"], row["status"], row["integral_percent"])
