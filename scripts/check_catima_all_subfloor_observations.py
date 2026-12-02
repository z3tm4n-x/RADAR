"""Batch observational check below/at the RADAR table edge, not a physical bound."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path
from typing import Any

import generate_catima_candidate as native
import iaea_stopping_reference as iaea
from check_catima_he_subfloor_model import BUNDLE, BUNDLE_SHA

THRESHOLDS = (1, 5, 10, 20, 40, 60, 100)


def compare(records: tuple[iaea.SourceRecord, ...], masses: dict[int, float],
            electronic: Callable[[int, int, float, int], float]) -> dict[str, Any]:
    """Direct predictions in MeV cm²/mg, with no interpolation or isotope rounding."""
    excluded: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for r in records:
        f = r.fields
        z = iaea.ATOMIC_NUMBERS.get(f["projectile_name"])
        if (z is None or z not in masses or f["phase"] != "s" or f["target_name"] not in ("Al", "Si")
                or f["ref_id"] in iaea.MODEL_REFERENCE_IDS):
            continue
        a = Decimal(f["ion_isotope"] or "0")
        if not a.is_finite() or a < z or a != a.to_integral_value():
            excluded["no_explicit_isotope_before_energy_selection"] += 1
            continue
        if f["energy_unit"] not in ("MeV/u", "keV/u", "MeV", "keV"):
            excluded["unsupported_energy_unit_before_energy_selection"] += 1
            continue
        e = iaea.energy_mev_per_nucleon(Decimal(f["energy"]), f["energy_unit"], int(a))
        if e > Decimal("0.01"):
            continue
        if f["stopping_unit"] not in ("MeV/(mg/cm2)", "E-15eV cm2/atom") or (
                f["stopping_unit"] == "E-15eV cm2/atom" and not f["target_mass_atom_ratio"]):
            excluded["unsupported_stopping_conversion_in_energy_band"] += 1
            continue
        obs = float(iaea.native_stopping_mev_cm2_g(
            Decimal(f["stopping_power"]), f["stopping_unit"],
            Decimal(f["target_mass_atom_ratio"]) if f["target_mass_atom_ratio"] else None)) / 1000
        target = 14 if f["target_name"] == "Si" else 13
        calc = electronic(z, int(a), float(e), target)
        edge = electronic(z, int(a), .01, target)
        if not all(isfinite(x) and x > 0 for x in (obs, calc, edge)):
            raise ValueError("Nonpositive or nonfinite observation/prediction.")
        if calc > edge * (1 + 1e-12):
            raise ValueError("Native electronic stopping exceeds the assumed edge maximum.")
        rows.append({"record": r.csv_record_number, "ref": f["ref_id"], "z": z, "isotope": int(a),
                     "target": target, "energy_mev_per_a": float(e), "measured": obs, "native": calc,
                     "native_at_edge": edge, "source_mass_matches": float(a) == masses[z]})
    groups = []
    for target in (13, 14):
        for exact in (False, True):
            sub = [v for v in rows if v["target"] == target and (not exact or v["source_mass_matches"])]
            by_z = sorted({v["z"] for v in sub})
            groups.append({"target": target, "selection": "exact_Z_A" if exact else "same_Z_any_isotope",
                           "records": len(sub), "references": sorted({r["ref"] for r in sub}),
                           "represented_z": by_z, "no_selected_record_z": sorted(set(masses) - set(by_z)),
                           "energy_min_mev_per_a": min((r["energy_mev_per_a"] for r in sub), default=None),
                           "maximum_observed": max((r["measured"] for r in sub), default=None),
                           # A row crossing a threshold which its model NEVER reaches in the band.
                           "model_excluded_but_observed_ge": {str(t): [r["record"] for r in sub
                               if r["native_at_edge"] < t <= r["measured"]] for t in THRESHOLDS}
                           if target == 14 else None,
                           "same_energy_threshold_disagreements": {
                               str(t): {"observed_only": sum(v["native"] < t <= v["measured"] for v in sub),
                                        "model_only": sum(v["measured"] < t <= v["native"] for v in sub)}
                               for t in THRESHOLDS} if target == 14 else None})
    return {"schema": "radar.catima.all_ion_subfloor_observations.v1", "units": "MeV cm2/mg",
            "scope": "Discrete central electronic stopping values from the IAEA compilation only; "
                     "not an experimentally established envelope or an uncertainty on spectral counts.",
            "physical_accuracy_verified": False, "normative_export_allowed": False,
            "exclusions": dict(sorted(excluded.items())), "groups": groups, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if native.sha256(BUNDLE) != BUNDLE_SHA:
        raise ValueError("Unrecognised CATIMA bundle.")
    bundle = json.loads(BUNDLE.read_bytes())
    roster = {r["z"]: r["mass_parameter_u"] for r in bundle["projectiles"]}
    if len(roster) != 84:
        raise ValueError("Incomplete OST roster.")
    archive = iaea.load_archives()
    backend = native.load_backend()
    cfg = native.configuration(backend)
    if cfg.get() != bundle["backend_configuration"]:
        raise ValueError("Mismatched backend configuration.")
    mats = {n: backend.get_material(n) for n in (13, 14)}

    def electronic(z: int, a: int, e: float, target: int) -> float:
        projectile = backend.Projectile(a, z, z)
        projectile.T(e)
        return float(backend.sezi_dedx_e(projectile, mats[target], cfg)) / 1000

    result = compare(archive.records, roster, electronic)
    result.update(bundle_sha256=BUNDLE_SHA, iaea_sha256=dict(archive.archive_sha256))
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
