"""Read existing NIST and IAEA evidence at/below the CATIMA He-4 floor.

The Al comparison curve is a specified model hypothesis, not a fit to these
observations. No native program, nuclear subtraction, interpolation or export.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

from iaea_stopping_reference import (
    IaeaArchive, MODEL_REFERENCE_IDS, energy_mev_per_nucleon, load_archives,
    native_stopping_mev_cm2_g,
)
from radar.validation.nist_astar import AstarArchive, load_astar_archive

ROOT = Path(__file__).resolve().parents[1]
COEFFICIENT = 96.3963187044
POWER = .45
Row = dict[str, Any]


def observations(archive: IaeaArchive, target: str) -> Row:
    if target not in ("Al", "Si"):
        raise ValueError("Only solid elemental Al or Si is in scope.")
    rows: list[Row] = []
    mass_inventory: Counter[str] = Counter()
    for r in archive.records:
        f = r.fields
        if (f["projectile_name"] != "He" or f["target_name"] != target or f["phase"] != "s"
                or f["ref_id"] in MODEL_REFERENCE_IDS):
            continue
        mass_inventory[f["ion_isotope"]] += 1
        if not f["ion_isotope"] or Decimal(f["ion_isotope"]) != 4:
            continue
        u = 1000 * energy_mev_per_nucleon(Decimal(f["energy"]), f["energy_unit"], 4)
        if u > 10:
            continue
        stopping = float(native_stopping_mev_cm2_g(
            Decimal(f["stopping_power"]), f["stopping_unit"],
            Decimal(f["target_mass_atom_ratio"]) if f["target_mass_atom_ratio"] else None))
        record: Row = {
            "csv_record_number": r.csv_record_number, "ref_id": f["ref_id"],
            "energy_kev_per_u": float(u), "whole_ion_energy_kev": float(4 * u),
            "electronic_mev_cm2_g": stopping,
            "electronic_let_mev_cm2_mg": stopping / 1000,
            "reported_percent_error_literal": f["percentage_error"],
        }
        if target == "Al":
            floor = COEFFICIENT * float(u) ** POWER
            record.update(model_curve_mev_cm2_g=floor, observed_over_curve=stopping / floor)
        rows.append(record)
    refs = {r.fields["ref_id"]: r.fields for r in archive.references}
    by_ref = []
    for ref, count in sorted(Counter(r["ref_id"] for r in rows).items()):
        energies = [r["energy_kev_per_u"] for r in rows if r["ref_id"] == ref]
        by_ref.append({**refs[ref], "records": count,
                       "min_kev_per_u": min(energies), "max_kev_per_u": max(energies)})
    result: Row = {
        "explicit_he4_records": len(rows),
        "nonmodel_isotope_tokens_before_energy_selection": dict(sorted(mass_inventory.items())),
        "min_kev_per_u": min((r["energy_kev_per_u"] for r in rows), default=None),
        "max_kev_per_u": max((r["energy_kev_per_u"] for r in rows), default=None),
        "by_ref": by_ref, "observations": rows,
    }
    if target == "Al":
        result.update(
            central_values_below_curve=sum(r["observed_over_curve"] < 1 for r in rows),
            minimum_ratio_record=min(rows, key=lambda x: x["observed_over_curve"], default=None))
    else:
        result.update(
            central_values_at_or_above_1_mev_cm2_mg=sum(r["electronic_let_mev_cm2_mg"] >= 1 for r in rows),
            maximum_electronic_let_record=max(rows, key=lambda x: x["electronic_let_mev_cm2_mg"], default=None))
    return result


def astar_al(archive: AstarArchive) -> list[Row]:
    # Native nodes only, He total kinetic energy (MeV), not energy per u.
    by_energy = {r.energy_mev_total: r for r in archive.material(13).rows}
    return [{"energy_mev_total": r.energy_mev_total, "electronic_mev_cm2_g": r.stopping_electronic_mev_cm2_g,
             "total_mev_cm2_g": r.stopping_total_mev_cm2_g, "range_csda_g_cm2": r.range_csda_g_cm2,
             "range_projected_g_cm2": r.range_projected_g_cm2}
            for r in (by_energy[e] for e in (.001, .035, .04, .045))]


def report(iaea: IaeaArchive, astar: AstarArchive) -> Row:
    return {
        "schema_version": "radar.catima_he_floor_references.v1", "status": "INCOMPLETE",
        "normative_export_allowed": False, "physical_bound_established": False,
        "sha256": {**dict(iaea.archive_sha256), "STAR.tar.gz": astar.archive_sha256},
        "iaea_excluded_model_ref_ids": sorted(MODEL_REFERENCE_IDS),
        "al_model_curve": {"units": "MeV cm2/g", "u_units": "keV per unit A",
                           "formula": "coefficient*u**power", "coefficient": COEFFICIENT, "power": POWER},
        "iaea_al": observations(iaea, "Al"), "iaea_si": observations(iaea, "Si"),
        "astar_he4_al": astar_al(astar),
        "scope": [
            "IAEA central values under the compilation electronic-stopping convention, not total stopping.",
            "Experiment-by-experiment nuclear subtraction, independence and uncertainty coverage not verified.",
            "No energy interpolation or point at zero. Agreement at observed energies is not an envelope.",
            "ASTAR CSDA range is a model of mean path to rest, not an upper physical track limit.",
            "No cross-material substitution, new calibration, production change or release qualification.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iaea-dir", type=Path, default=ROOT / "research/iaea_stopping_20261031")
    parser.add_argument("--star", type=Path, default=ROOT / "research/nist_star_20261031/STAR.tar.gz")
    parser.add_argument("--output", type=Path, help="New report file, default: standard output")
    args = parser.parse_args()
    data = report(load_archives(args.iaea_dir / "data.zip", args.iaea_dir / "references.zip"),
                  load_astar_archive(args.star))
    encoded = json.dumps(data, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(encoded)


if __name__ == "__main__":
    main()
