"""One-way validation of the proton tables. No data are fitted or deployed."""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import json
from math import log, log10
from pathlib import Path
from statistics import median
import sys
from typing import Any

import generate_catima_candidate as native
from build_catima_proton_tables import MASS_U
from iaea_stopping_reference import MODEL_REFERENCE_IDS, load_archives, native_stopping_mev_cm2_g

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radar.validation.pstar_silicon import (  # noqa: E402
    pstar_silicon_from_archive, pstar_knots,
)


def electronic(b: Any, p: Any, mat: Any, cfg: Any, energy: float) -> float:
    p.T(energy / MASS_U)
    target = mat.get_element(0)
    return float(b.dedx(p, mat, cfg)) - native.nuclear_stopping(
        1, MASS_U, target.Z, target.A, energy / MASS_U)


def bethe(energy: float, z: int) -> float:
    """Independent scale check in MeV cm²/g; not an alternate RADAR provider.

    Geant4 Physics Reference Manual, Hadron and Ion Ionisation (170)-(171):
    T_up = T_max; include spin and density, omit shell and higher corrections.
    PDG material parameters only, not muon stopping values (see protocol).
    """
    mass, a, k, x0, x1, i_ev, cbar = {
        13: (26.9815385, .0802, 3.6345, .1708, 3.0127, 166., 4.2395),
        14: (28.0855, .1492, 3.2546, .2015, 2.8716, 173., 4.4355),
    }[z]
    mp, me = 938.27208943, .51099895069
    gamma = 1 + energy / mp
    bg2 = gamma**2 - 1
    beta2 = bg2 / gamma**2
    x = log10(bg2) / 2
    if not (10_000 <= energy <= 100_000 and x0 <= x < x1):
        raise ValueError("Check restricted to intermediate Sternheimer branch at 10–100 GeV.")
    delta = log(bg2) - cbar + a * (x1 - x)**k
    tmax = 2*me*bg2 / (1 + 2*gamma*me/mp + (me/mp)**2)
    spin = (tmax / (2*(energy + mp)))**2
    return .307075 * z / (2*mass*beta2) * (
        log(2*me*bg2*tmax / (i_ev*1e-6)**2) - 2*beta2 - delta + spin)


def main() -> None:
    backend = native.load_backend()
    cfg = native.configuration(backend, no_radiative=True)
    total = native.configuration(backend)
    al, si = (backend.get_material(z) for z in (13, 14))
    proton = backend.Projectile(MASS_U, 1, 1)
    archive = ROOT / "research/nist_star_20261031/STAR.tar.gz"
    pstar_si = pstar_silicon_from_archive(archive)
    results: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for i, row in enumerate(zip(*pstar_knots(archive, "13"), strict=True)):
        e, el, nu, r, _ = map(float, row)
        if e != pstar_si.energy_mev[i]:
            raise ValueError("PSTAR Al and Si energies disagree.")
        if e < 0.1:
            continue
        se = electronic(backend, proton, si, cfg, e)
        sn = native.nuclear_stopping(1, MASS_U, 14, si.get_element(0).A, e / MASS_U)
        for label, model, reference in (
            ("Al CSDA", backend.range(proton, al, total), r),
            ("Al total", backend.dedx(proton, al, total), el + nu),
            ("Si electronic", se, 1000*pstar_si.let_electronic_mev_cm2_mg[i]),
            ("Si nuclear", sn, 1000*pstar_si.let_nuclear_mev_cm2_mg[i]),
            ("Si total", se + sn, 1000*pstar_si.let_total_mev_cm2_mg[i]),
        ):
            results[label].append((e, 100*(model/reference - 1)))
    controls = {}
    for label, rows in results.items():
        controls[label] = {
            "knots": len(rows),
            "worst_MeV_percent": max(rows, key=lambda x: abs(x[1])),
            "worst_above_100_MeV_percent": max(
                (x for x in rows if x[0] >= 100), key=lambda x: abs(x[1])),
        }

    # Archive holds both reference models and experiments. Preserve repetitions;
    # neither each row nor every publication is an independent calibration.
    obs: dict[tuple[str, str], list[tuple[str, float, float]]] = defaultdict(list)
    for record in load_archives().records:
        f = record.fields
        target = f["target_name"]
        if (target not in ("Al", "Si") or f["phase"] != "s" or f["projectile_name"] != "H"
                or f["ref_id"] in MODEL_REFERENCE_IDS or f["ion_isotope"] != "1.0"):
            continue
        e = float(f["energy"]) / 1000
        if f["energy_unit"] == "keV/u":
            e *= MASS_U
        elif f["energy_unit"] != "keV":
            raise ValueError("Unexpected proton energy unit.")
        if not 0.1 <= e <= 100_000:
            continue
        ref = native_stopping_mev_cm2_g(
            Decimal(f["stopping_power"]), f["stopping_unit"], Decimal(f["target_mass_atom_ratio"]))
        val = electronic(backend, proton, al if target == "Al" else si, cfg, e)
        band = "0.1-1" if e < 1 else "1-10" if e < 10 else "10+"
        obs[target, band].append((f["ref_id"], e, 100*(val/float(ref) - 1)))
    stats = {}
    for (target, band), records in sorted(obs.items()):
        stats[f"{target} {band}"] = {
            "rows": len(records), "references": len({r[0] for r in records}),
            "min_MeV": min(r[1] for r in records), "max_MeV": max(r[1] for r in records),
            "median_percent": median(r[2] for r in records),
            "median_absolute_percent": median(abs(r[2]) for r in records),
        }
    high = {}
    for z, mat in ((13, al), (14, si)):
        energies = [10 ** (n/100) for n in range(400, 501)]
        residuals = [(e, 100*(electronic(backend, proton, mat, cfg, e) / bethe(e, z) - 1))
                     for e in energies]
        high[str(z)] = max(residuals, key=lambda pair: abs(pair[1]))
    print(json.dumps({"PSTAR": controls, "IAEA": stats, "high_MeV_percent": high},
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
