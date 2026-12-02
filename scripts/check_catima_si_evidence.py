"""Describe experimental checkpoints of electronic stopping in Si. No native run or fit.

The immutable input already compares CATIMA with records of the IAEA compilation at
their explicit isotope and exact energy. Its seven RADEF checkpoints are kept separate.
The separate runtime-table check uses RADAR's linear Si interpolant only where the
literal source mass and experimental isotope label are numerically equal.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping
from hashlib import sha256
import json
from math import floor, isfinite
from pathlib import Path
from typing import Any

from radar.shielding.catima_dataset import current_projectiles, load_catima_hze_dataset
from radar.shielding.primary_let import ElectronicLetTable

INPUT = Path(__file__).resolve().parents[1] / "outputs/iaea_stopping_comparison_20261031.json"
INPUT_SHA256 = "4ea2168385dde6c28034a37b2aea4cb8c84d3f1883a151319dfb2e8c36683dea"
BUNDLE = INPUT.with_name("catima_runtime_100_20261201.json")
BUNDLE_SHA256 = "a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283"
EDGES = (.01, .1, 1., 10., 30., 100., 400., 1000., 10000., 100000.)
Row = dict[str, Any]


def band(energy: float) -> int:
    if not isfinite(energy) or not EDGES[0] <= energy <= EDGES[-1]:
        raise ValueError("Energy outside the declared comparison domain.")
    return min(bisect_right(EDGES, energy) - 1, len(EDGES) - 2)


def quantile(sorted_values: list[float], q: float) -> float | None:
    """Linear order-statistic quantile at (n-1)*q, endpoints included."""
    if not sorted_values:
        return None
    r = (len(sorted_values) - 1) * q
    i = floor(r)
    return sorted_values[i] + (r - i) * (sorted_values[min(i + 1, len(sorted_values) - 1)]
                                         - sorted_values[i])


def describe(rows: list[Row]) -> Row:
    values = sorted(100. * abs(r["signed_relative_difference"]) for r in rows)
    return {
        "records": len(rows),
        "distinct_raw_records": len({r["duplicate_group_id"] for r in rows}),
        "reference_ids": sorted({r["ref_id"] for r in rows}),
        "distinct_z": len({r["z"] for r in rows}),
        "distinct_isotopes": len({(r["z"], r["mass_number"]) for r in rows}),
        "distinct_isotope_energy_keys": len({(r["z"], r["mass_number"], r["energy_mev_per_nucleon"])
                                             for r in rows}),
        "observed_min_mev_u": min((r["energy_mev_per_nucleon"] for r in rows), default=None),
        "observed_max_mev_u": max((r["energy_mev_per_nucleon"] for r in rows), default=None),
        "absolute_residual_percent": {
            k: quantile(values, q) for k, q in (("p50", .5), ("p90", .9), ("p95", .95))
        },
    }


def evidence(archive: Row, roster: list[Row]) -> Row:
    if (archive["schema_version"] != "radar.iaea_experimental_stopping_comparison.v1"
            or archive["status"] != "INCOMPLETE" or archive["normative_export_allowed"] is not False
            or archive["physical_accuracy_verified"] is not False):
        raise ValueError("Expected the diagnostic, non-release archive.")
    rows = [r for r in archive["rows"] if r["material_z"] == 14]
    grouped: dict[tuple[int, int], list[Row]] = defaultdict(list)
    bins: list[list[Row]] = [[] for _ in EDGES[:-1]]
    for r in rows:
        calc = r["native_prediction_electronic_mev_cm2_g"]
        obs = r["stopping_native_mev_cm2_g"]
        if (not isfinite(calc) or calc <= 0 or not isfinite(obs) or obs <= 0
                or calc / obs - 1. != r["signed_relative_difference"]):
            raise ValueError("Residual is not CATIMA electronic versus experimental stopping.")
        grouped[r["z"], r["mass_number"]].append(r)
        bins[band(r["energy_mev_per_nucleon"])].append(r)
    z_values = {z for z, _ in grouped}
    classes: dict[str, list[int]] = {
        "same_z_and_numeric_a": [], "same_z_only": [], "no_same_z": [],
    }
    for ion in roster:
        z, a = ion["z"], ion["mass_parameter_u"]
        key = ("same_z_and_numeric_a" if (z, a) in grouped else
               "same_z_only" if z in z_values else "no_same_z")
        classes[key].append(z)
    radef = [{
        k: r[k] for k in ("z", "mass_number", "energy_mev_per_nucleon", "measured_let_mev_cm2_mg",
                          "native_electronic_let_mev_cm2_mg", "reported_uncertainty_literal",
                          "electronic_signed_relative_difference", "nuclear_subtraction_in_measurement_verified")
    } for r in archive["radef_checkpoints"] if r["material_z"] == 14]
    return {
        "schema_version": "radar.catima_si_evidence.v1",
        "status": "INCOMPLETE", "normative_export_allowed": False,
        "statistic": "unweighted IAEA record quantiles, linear (n-1)*p; "
                     "100*abs(CATIMA electronic / experimental - 1); neither tolerance nor uncertainty",
        "iaea_si": describe(rows),
        "iaea_si_exact_raw_unique": describe(list({r["duplicate_group_id"]: r for r in rows}.values())),
        "energy_bands": [{"lower": lo, "upper": hi, "include_upper": hi == EDGES[-1],
                          **describe(group)} for lo, hi, group in zip(EDGES[:-1], EDGES[1:], bins, strict=True)],
        "iaea_si_isotopes": [{"z": z, "mass_number": a, **describe(group),
                              "observed_energies_mev_u": sorted({r["energy_mev_per_nucleon"] for r in group})}
                             for (z, a), group in sorted(grouped.items())],
        "iaea_si_u92_record_count": sum(r["z"] == 92 for r in rows),
        "positive_ost_roster_comparison": classes,
        "radef_si_separate": radef,
        "interpretation": [
            "Discrete checkpoints, not interpolated isotope or energy coverage; empty means no selected record.",
            "Independent experiment count and separation of nuclear loss in each original publication unknown.",
            "RADEF may overlap IAEA; never pooled. Numeric source mass equality is not isotope identification.",
            "Not an absolute range, transmitted spectrum, physical accuracy or release test.",
        ],
    }


def read_pinned(path: Path) -> Row:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != INPUT_SHA256:
        raise ValueError("The fixed IAEA/CATIMA comparison SHA256 does not match.")
    data: Row = json.loads(raw)
    return data


def matched_runtime(rows: list[Row], tables: Mapping[int, ElectronicLetTable]) -> Row:
    """Compare the deployed table, not a nearby isotope, against the same observed points."""
    points = []
    for r in rows:
        table = tables.get(r["z"])
        if r["material_z"] != 14 or table is None or table.mass_parameter_u != r["mass_number"]:
            continue
        energy, nodes, let = r["energy_mev_per_nucleon"], table.si_energy, table.si_electronic_let
        if not nodes[0] <= energy <= nodes[-1]:
            raise ValueError("Matched Si evidence lies outside the candidate table; no extrapolation.")
        i = bisect_left(nodes, energy)
        if nodes[i] == energy:
            calculated = let[i]
        else:
            fraction = (energy - nodes[i-1]) / (nodes[i] - nodes[i-1])
            calculated = let[i-1] + fraction * (let[i] - let[i-1])
        measured = r["stopping_native_mev_cm2_g"] / 1000
        native = r["native_prediction_electronic_mev_cm2_g"] / 1000
        points.append({"csv_record_number": r["csv_record_number"], "z": r["z"], "a": r["mass_number"],
                       "energy_mev_u": energy, "table_let_mev_cm2_mg": calculated,
                       "measured_mev_cm2_mg": measured, "native_mev_cm2_mg": native,
                       "table_vs_measured_pct": 100 * (calculated / measured - 1),
                       "table_vs_native_pct": 100 * (calculated / native - 1)})
    physical = sorted(abs(p["table_vs_measured_pct"]) for p in points)
    return {"bundle_sha256": BUNDLE_SHA256, "records": len(points),
            "matched_z": sorted({p["z"] for p in points}),
            "p50_absolute_table_vs_measured_pct": quantile(physical, .5),
            "p90_absolute_table_vs_measured_pct": quantile(physical, .9),
            "max_absolute_table_vs_native_pct": max(
                (abs(p["table_vs_native_pct"]) for p in points), default=None),
            "points": points}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--bundle", type=Path, default=BUNDLE, help="Pinned 100/decade Al/Si candidate")
    parser.add_argument("--output", type=Path, help="New JSON report (default: standard output)")
    args = parser.parse_args()
    archived = read_pinned(args.input)
    result = evidence(archived, current_projectiles())
    dataset = load_catima_hze_dataset(args.bundle, expected_sha256=BUNDLE_SHA256)
    if (dataset.manifest["backend_configuration"] != archived["native_configuration"] or
            dataset.manifest["materials"] != [{k: m[k] for k in ("z", "atomic_mass_u", "density_g_cm3")}
                                               for m in archived["native_materials"]]):
        raise ValueError("The runtime and experimental-control configurations or materials differ.")
    result["runtime_table_same_z_a"] = matched_runtime(archived["rows"], dataset.tables_by_z)
    encoded = json.dumps({**result, "input_sha256": INPUT_SHA256}, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(encoded)


if __name__ == "__main__":
    main()
