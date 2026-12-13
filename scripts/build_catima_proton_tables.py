"""Reproduce the two offline proton tables from the authenticated CATIMA wheel.

Run with CPython 3.12 -B; inputs are the same isolated artifacts as the HZE
builder. Never writes to the package. Energies exposed by RADAR are kinetic
MeV per proton, not the backend's MeV/u. No PSTAR or workbook data are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import generate_catima_candidate as native

# CODATA 2022, proton mass in u (not neutral hydrogen or mass number).
MASS_U = 1.0072764665789
AL = "proton_al_range.csv"
SI = "proton_si_let.csv"
CONFIG = {"z_effective": 1, "corrections": 0, "calculation": 1, "low_energy": 0,
          "scattering": 255, "scattering_factor": 1.0}


def grid(ppd: int) -> list[float]:
    # Pin all formula boundaries, in particular the radiative switch in Al.
    nodes = {10 ** (i / ppd) for i in range(-ppd, 5 * ppd + 1)}
    # AP9's first shielded bin is centred on 0.1 MeV; its left edge
    # (0.09576 MeV) needs real transport data on both sides. Retain the
    # common grid above 0.1 exactly, even on refinement.
    nodes.update(10 ** (i / ppd) for i in range(math.ceil(ppd*math.log10(.09)), -ppd))
    nodes.add(.09)
    return sorted(nodes | {MASS_U * t for t in (10, 30, 50_000)})


def build(backend: Any, ppd: int) -> tuple[dict[str, bytes], dict[str, float]]:
    cfg = native.configuration(backend)
    nonrad = native.configuration(backend, no_radiative=True)
    if cfg.get() != CONFIG or nonrad.get() != {**CONFIG, "corrections": 8}:
        raise ValueError("CATIMA configuration changed.")
    al, si = backend.get_material(13), backend.get_material(14)
    for material, z, mass in ((al, 13, 26.9815), (si, 14, 28.0855)):
        target = material.get_element(0)
        if (material.ncomponents(), target.Z, target.A, target.stn) != (1, z, mass, 1):
            raise ValueError("Unexpected elemental target.")
    p = backend.Projectile(MASS_U, 1, 1)
    rows = {
        AL: ["energy_mev,stopping_mev_cm2_g,range_g_cm2"],
        SI: ["energy_mev,let_electronic_mev_cm2_mg,let_nuclear_mev_cm2_mg,let_total_mev_cm2_mg"],
    }

    def inverse_stopping(e: float) -> float:
        p.T(e / MASS_U)
        return 1.0 / float(backend.dedx(p, al, cfg))

    # CATIMA's native range has R(0.001 MeV/u)=0. Check that convention
    # directly, then integrate dE/S independently of its cached range spline.
    origin = 0.001 * MASS_U
    p.T(0.001)
    if abs(backend.range(p, al, cfg)) > 1e-14:
        raise ValueError("Unexpected CATIMA range origin.")
    prev, integral, last_range = origin, 0.0, 0.0
    worst_range = worst_electronic = 0.0
    energies = grid(ppd)
    lower = [origin * (energies[0] / origin) ** (i / 200) for i in range(1, 200)]
    for energy in lower + energies:
        # Four-point Gauss-Legendre; nodes are strictly inside each sector.
        mid, h = (energy + prev) / 2, (energy - prev) / 2
        integral += h * math.fsum(
            w * (inverse_stopping(mid - h*x) + inverse_stopping(mid + h*x))
            for x, w in ((0.3399810435848563, 0.6521451548625461),
                         (0.8611363115940526, 0.3478548451374538))
        )
        prev = energy
        if energy < energies[0]:
            continue
        t = energy / MASS_U
        p.T(t)
        stopping = backend.dedx(p, al, cfg)
        mass_range = backend.range(p, al, cfg)
        # In Si the diagnostic "total" is electronic + elastic nuclear,
        # not radiative stopping. Dose always takes the electronic term.
        total = backend.dedx(p, si, nonrad)
        nuclear = native.nuclear_stopping(1, MASS_U, 14, si.get_element(0).A, t)
        electronic = total - nuclear
        if not all(math.isfinite(x) and x > 0 for x in (
            mass_range - last_range, integral, stopping, electronic, nuclear,
        )):
            raise ValueError(f"Invalid proton response at {energy} MeV.")
        last_range = mass_range
        worst_range = max(worst_range, abs(mass_range / integral - 1))
        if t <= 10:
            direct = backend.sezi_dedx_e(p, si, nonrad)
            if not math.isfinite(direct) or direct <= 0:
                raise ValueError("Invalid CATIMA low-energy electronic stopping.")
            worst_electronic = max(worst_electronic, abs(electronic / direct - 1))
        rows[AL].append(f"{energy},{stopping},{mass_range}")
        rows[SI].append(f"{energy},{electronic/1000},{nuclear/1000},{total/1000}")

    checks = {"max_range_relative_to_gl4": worst_range,
              "max_electronic_relative_to_sezi": worst_electronic}
    if worst_range > 1e-3 or worst_electronic > 1e-12:
        raise ValueError(f"CATIMA cross-check failed: {checks}")
    return {f: ("\n".join(r) + "\n").encode("ascii") for f, r in rows.items()}, checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppd", type=int, choices=(100, 200, 400), default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables, checks = build(native.load_backend(), args.ppd)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, content in tables.items():
        with (args.output / name).open("xb") as out:
            out.write(content)
        print(name, len(content), content.count(b"\n") - 1, hashlib.sha256(content).hexdigest())
    print(json.dumps(checks, allow_nan=False))


if __name__ == "__main__":
    main()
