"""Conditional He-4 CSDA bound below the RADAR Al floor; not a native range to rest.

Use the retained CPython 3.12 CATIMA wheel and the authenticated 100/decade
bundle. The analytical inequality is documented in catima_hze_stage4_acceptance.md.
No new transport data are installed and no missing LET bins are filled.
"""
from __future__ import annotations

import argparse
import json
from math import exp, expm1, isclose, isfinite, log, nextafter
from pathlib import Path
from typing import Any

import generate_catima_candidate as native

BUNDLE = native.ROOT / "outputs/catima_runtime_100_20261201.json"
BUNDLE_SHA = "a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283"
EXTRA_PINS = {
    "source/catima-1.91/src/srim.cpp": "a7e57d628b611c3978df568245a3e521daf56b040751a68f3a44796b162538f1",
    "source/catima-1.91/include/catima/constants.h": "8c2f66d148be648297ada6d5fae3b3d6942add4682a9cfb70f0c6a014593c032",
}
RANGE_CEILING = .000268  # g/cm²; deliberately rounded UP
LET_CEILING = .56  # MeV cm²/mg; rounded UP


def charge_factor(u: float, z_target: int) -> float:
    """Dimensionless factor H, low-energy He branch; u in keV per source A."""
    if not isfinite(u) or not 0 < u <= 10 or z_target not in (13, 14):
        raise ValueError("Only positive He energies <=10 keV/A in Al or Si.")
    b = log(max(1., u))
    poly = .2865 + b*(.1266 + b*(-.001429 + b*(.02402 + b*(-.01135 + b*.001475))))
    correction = 1 + (.007 + .00005*z_target)*exp(-(7.6-b)**2)
    return -expm1(-min(30., poly)) * correction**2


def electronic_at(u: float, z_target: int, endpoint: float) -> float:
    if not isfinite(endpoint) or endpoint <= 0:
        raise ValueError("Invalid electronic stopping at the first table node.")
    h = charge_factor(u, z_target)  # validates u before the fractional power
    return endpoint * float((u / 10) ** .45) * h / charge_factor(10., z_target)


def ceilings(al_e10: float, si_e10: float) -> dict[str, float]:
    k = electronic_at(1., 13, al_e10)
    if not isfinite(si_e10) or si_e10 <= 0:
        raise ValueError("Invalid Si boundary.")
    r = .004*10**.55/(.55*k)  # dT_total[MeV] = .004 du, He-4
    if r >= RANGE_CEILING or si_e10/1000 >= LET_CEILING:
        raise ValueError("Rounded model ceilings do not dominate the analytical bounds.")
    return {"al_lower_coefficient_mev_cm2_g": k, "al_analytic_upper_g_cm2": r,
            "al_rounded_upper_g_cm2": RANGE_CEILING, "si_max_electronic_let_mev_cm2_mg": si_e10/1000,
            "si_rounded_upper_mev_cm2_mg": LET_CEILING}


def run(bundle: Path) -> dict[str, Any]:
    if native.sha256(bundle) != BUNDLE_SHA:
        raise ValueError("Requires the pinned 100/decade bundle.")
    for path, digest in EXTRA_PINS.items():
        if native.sha256(native.SOURCE / path) != digest:
            raise ValueError(f"Unmatched source: {path}")
    raw = json.loads(bundle.read_bytes())
    floor = {r["material_z"]: r for r in raw["rows"]
             if (r["z"], r["mass_parameter_u"], r["energy_mev_per_nucleon"]) == (2, 4., .01)}
    backend = native.load_backend()
    cfg = native.configuration(backend)
    if cfg.get() != raw["backend_configuration"] or cfg.get()["low_energy"] != 0:
        raise ValueError("The package configuration differs from the floor calculation.")
    # Finite native checkpoints across the algebraic charge clamp at u=1. These
    # verify the transcription; they are not an empirical test or an integral to rest.
    samples = sorted({1.e-6, 1.e-4, .001, .01, .1, .5, nextafter(1., 0.),
                      1., nextafter(1., 2.), 2., 4., 7., 10.})
    errors = []
    for z in (13, 14):
        mat = backend.get_material(z)
        p = backend.Projectile(4., 2, 2)
        e10 = floor[z]["stopping_electronic_mev_cm2_g"]
        for u in samples:
            p.T(u/1000)
            e = float(backend.sezi_dedx_e(p, mat, cfg))
            total = float(backend.dedx(p, mat, cfg))
            pred = electronic_at(u, z, e10)
            if not (isfinite(total) and total >= e > 0 and isclose(e, pred, rel_tol=2e-13)):
                raise ValueError("Native stopping does not support this source replay.")
            if u == 10 and not isclose(total, e10 + floor[z]["stopping_nuclear_mev_cm2_g"], rel_tol=2e-13):
                raise ValueError("Total stopping at the table boundary differs.")
            errors.append(abs(e/pred-1))
    return {"schema": "radar.catima.he4.subfloor_model.v1", "bundle_sha256": BUNDLE_SHA,
            "source_package_pins": {**native.PINS, **EXTRA_PINS},
            "configuration": cfg.get(), "native_samples_kev_per_source_a": samples,
            "max_native_electronic_replay_relative_difference": max(errors),
            "comparison_count": len(errors),
            **ceilings(floor[13]["stopping_electronic_mev_cm2_g"], floor[14]["stopping_electronic_mev_cm2_g"]),
            "assumption": "Formal continuation of positive-energy CATIMA stopping to zero in deterministic CSDA.",
            "native_range_origin_mev_per_source_a": .001, "table_floor_mev_per_source_a": .01,
            "normative_export_allowed": False, "absolute_physical_range_bound_verified": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(run(args.bundle), indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.output is None:
        print(data, end="")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(data)


if __name__ == "__main__":
    main()
