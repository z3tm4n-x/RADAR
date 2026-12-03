"""Compare ordinary and common-panel GL4 incident folds with the same inner response."""
from __future__ import annotations

import argparse
from itertools import product
from math import fsum, isclose
from pathlib import Path
from typing import Any

from compare_stage4_secondary_matrix import DEFAULT, SHIELDS, metrics, read
from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.validation.report_io import write_new_json_report

Row = dict[str, Any]
Key = tuple[str, str, str, int]
ROSTER = set(product(("LEO", "GEO", "HEO"), ("gcr", "sep", "erb"), ("peak", "cumulative"), (2, 4)))
EDGES = list(log_bin_edges_from_centers(OUT))
VERSIONS = {"erb": "ost_appendix_a_v3", "gcr": "ost_134_1044_2007_change_2_appendix_v_v4",
            "sep": "ost_134_1044_2007_change_2_appendix_b_v1"}
METRICS = ("abs_integral_difference_over_fine", "count_l1_over_fine", "shape_total_variation")
COMPARISONS = ("centre_vs_gl4_level2", "centre_vs_gl4_level4", "gl4_level2_vs_level4")


def discrepancy(a: list[float], b: list[float], shield: float) -> Row:
    out = metrics(a, b)
    x, y = out["integral_coarse"], out["integral_fine"]
    if not shield and (x or y):
        raise ValueError("Nonzero secondary output at zero shield.")
    if not shield:
        state = "zero_shield_identity"
    elif not x and not y:
        state = "both_represented_outputs_zero"
    elif not x:
        state = "only_first_zero"
    elif not y:
        state = "only_second_zero"
    else:
        state = "both_positive"
    return {**out, "state": state, "signed_first_minus_second_over_second": (x-y)/y if y else None}


def collect(obj: Row, *, panels: bool) -> dict[float, tuple[Row, dict[Key, Row]]]:
    schema = "secondary_common_gl4_batch" if panels else "secondary_centre_batch"
    if (obj["schema"] != f"radar.stage4.{schema}.v1" or obj["preflight"] is not False
            or obj["status"] != "INCOMPLETE" or obj["normative_export_allowed"] is not False
            or obj["physical_accuracy_verified"] is not False or obj["source_grid_levels"] != [2, 4]
            or obj["output_centres_mev"] != list(OUT) or obj["depth_steps"] != 24 or obj["survival_steps"] != 64
            or obj["mt3_policy"] != "legacy_complete_mapped_output_bin_or_unity"):
        raise ValueError("Incompatible inner response, exit grid, schema or release metadata.")
    if panels and (obj["source_extrapolation"] is not False or obj["time_factor"] != "none"
                   or obj["outer_gl4_convergence_verified"] is not False):
        raise ValueError("Incompatible point-source GL4 metadata.")
    jobs = {}
    for j in obj["jobs"]:
        d = j["shield_g_cm2"]
        rows: dict[Key, Row] = {}
        if (d in jobs or d not in SHIELDS or j["physical_response_calls"] != j["planned_distinct_responses"]
                or not (j["physical_response_calls"] > 0 if d else j["physical_response_calls"] == 0)):
            raise ValueError("Incomplete thickness or response inventory.")
        for r in j["rows"]:
            key = o, s, m, n = r["orbit"], r["source"], r["mode"], r["level"]
            unit = "cm^-2 s^-1" if m == "peak" else "cm^-2"
            if (key in rows or key not in ROSTER or r["time_factor"] != "none" or r["unit"] != unit
                    or r["incident_unit"] != f"{unit} MeV^-1" or r["edges_mev"] != EDGES
                    or r["version"] != VERSIONS[s] or r["shield_g_cm2"] != d
                    or r["status"] != ("INCOMPLETE" if d else "zero_shield_secondary_identity")):
                raise ValueError("Duplicate or incompatible source, version, units or complete exit edges.")
            if (len(r["counts"]) != len(OUT) or r["integral"] != fsum(r["counts"])
                    or len(r["density_per_mev"]) != len(OUT) or any(
                        not isclose(p*(b-a), v, rel_tol=3e-15)
                        for p, v, a, b in zip(r["density_per_mev"], r["counts"], EDGES[:-1], EDGES[1:], strict=True))):
                raise ValueError("Inconsistent total or differential histogram.")
            rows[key] = r
        if set(rows) != ROSTER:
            raise ValueError("Missing source, orbit, mode or level.")
        jobs[d] = j, rows
    if set(jobs) != set(SHIELDS):
        raise ValueError("Missing shield.")
    return jobs


def compare(original: Row, panels: Row, expected_xy: dict[Key, str]) -> list[Row]:
    a, b = collect(original, panels=False), collect(panels, panels=True)
    if set(expected_xy) != ROSTER:
        raise ValueError("Incomplete reference source inventory.")
    result = []
    for d in SHIELDS:
        (ja, ra), (jb, rb) = a[d], b[d]
        if any(ja[k] != jb[k] for k in ("depth_crossings", "depth_budget_exceeded")):
            raise ValueError("Different inner depth partition.")
        for o, s, m in sorted({k[:3] for k in ROSTER}):
            c, g = [], []
            for n in (2, 4):
                key = o, s, m, n
                ca, gb = ra[key], rb[key]
                if not ca["xy_sha256"] == gb["xy_sha256"] == expected_xy[key]:
                    raise ValueError("Source ordinates or input energies do not match.")
                c.append(ca["counts"])
                g.append(gb["counts"])
            if s == "erb" and (expected_xy[o,s,m,2] != expected_xy[o,s,m,4] or c[0] != c[1] or g[0] != g[1]):
                raise ValueError("Fixed native ERB input must give the same fold at both levels.")
            result.append({"orbit": o, "source": s, "mode": m, "shield_g_cm2": d, "unit": ca["unit"],
                           "independent_source_grid_refinement": s != "erb",
                           "xy_sha256_by_level": [expected_xy[o,s,m,n] for n in (2,4)],
                           COMPARISONS[0]: discrepancy(c[0], g[0], d), COMPARISONS[1]: discrepancy(c[1], g[1], d),
                           COMPARISONS[2]: discrepancy(g[0], g[1], d)})
    return result


def summary(rows: list[Row]) -> Row:
    out: Row = {}
    for s in VERSIONS:
        active = [r for r in rows if r["source"] == s]
        by_method = {}
        for method in COMPARISONS:
            states = [r[method]["state"] for r in active]
            block: Row = {"states": {v: states.count(v) for v in sorted(set(states))}}
            for metric in METRICS:
                defined = [r for r in active if r[method][metric] is not None]
                worst = max(defined, key=lambda r: r[method][metric]) if defined else None
                block[metric] = {"defined": len(defined), "at_or_above_one_percent": sum(
                    r[method][metric] >= .01 for r in defined), "maximum": worst[method][metric] if worst else None,
                    "maximum_case": {k: worst[k] for k in ("orbit","mode","shield_g_cm2")} if worst else None}
            by_method[method] = block
        out[s] = by_method
    return out


def main() -> None:
    from stage4_secondary_batch_operator import catalog
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centre", type=Path, default=DEFAULT/"secondary_batch_matrix_20261203a.json.gz")
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    centre, csha = read(args.centre)
    gl4, gsha = read(args.panels)
    expected_xy = {(r["orbit"],r["source"],r["mode"],r["level"]): r["xy_sha256"] for r in catalog()}
    rows = compare(centre, gl4, expected_xy)
    write_new_json_report(args.output, {"schema":"radar.stage4.secondary_centre_vs_common_gl4.v1",
        "centre_sha256":csha, "gl4_sha256":gsha, "status":"INCOMPLETE", "normative_export_allowed":False,
        "global_physical_accuracy_verified":False, "fixed_inner":"legacy MT3, shared depth 24, survival 64",
        "metric_reference":"second operand: GL4 on specified level or GL4 level4 for grid comparison",
        "scope":"81 complete exit bins; zero represented output does not establish zero physical production. "
                "For ERB both levels use the identical native grid. Centre and GL4 also differ in how the "
                "finite point-spectrum support is treated at its ends. No GL4 order/refinement test.",
        "summary":summary(rows), "rows":rows})


if __name__ == "__main__":
    main()
