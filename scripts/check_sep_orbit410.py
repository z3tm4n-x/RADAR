"""4.10.1: independent Appendix B to orbit check. No shielding or belt calculation."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import log2
from pathlib import Path

import numpy as np

from radar.core.types import SpectrumQuantity
from radar.pipelines.execution import JointSources, build_pipeline_source_models
from radar.pipelines.sep_source_products import apply_ost_geomagnetic_penetration_to_sep_products
from radar.shielding.mission_grids import mission_grids
from scripts.check_gcr_orbit410 import check_nodes, measure
from scripts.check_zh_m2 import MONTH, R, trajectory
from scripts.compare_spectra410 import store_csv
from scripts.run_comparison410 import SCENARIOS, validate
from scripts.stage410_plan import Case, ORBITS

# Direct transcription of the rows used by these scenarios, printed pp. 95–100.
# The eight entries are tables B.1–4 (fluence), B.5–8 (peak per sr).
ROWS = {
    (1, 0.1): (7.991, 9.636, 1.464, 2.986, 2.037, 10.86, 1.459, 2.988),
    (2, 0.1): (8.253, 12.732, 1.420, 2.910, 2.320, 14.20, 1.393, 2.920),
    (32, 0.1): (9.367, 15.970, 1.389, 2.650, 3.279, 18.21, 1.356, 2.610),
    (64, 0.1): (9.671, 14.645, 1.392, 2.620, 3.500, 16.85, 1.366, 2.520),
    (128, 0.1): (9.942, 14.276, 1.400, 2.602, 3.684, 16.06, 1.390, 2.457),
    (32, 0.01): (9.810, 14.782, 1.420, 2.500, 3.893, 15.25, 1.445, 2.480),
    (64, 0.01): (9.978, 14.562, 1.440, 2.474, 4.064, 14.15, 1.480, 2.350),
    (128, 0.01): (10.127, 14.468, 1.450, 2.460, 4.253, 12.97, 1.526, 2.340),
}
WOLF = (7.1, 19.4, 63.2, 98.4, 107.4, 104.9, 82.0, 55.1, 34.5, 21.3, 11.7)
# Index by Z, not by position among the nonzero columns.
SYMBOL = "- H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni".split()
AQ = (
    0,
    1,
    2,
    2.30,
    2,
    2.20,
    2.07,
    2.16,
    2.26,
    2.48,
    2.44,
    2.65,
    2.62,
    2.81,
    2.80,
    2.98,
    2.97,
    3.23,
    3.49,
    3.31,
    3.31,
    3.48,
    3.80,
    3.95,
    3.96,
    4.11,
    4.12,
    4.28,
    4.29,
)
K = (
    0,
    1,
    1.23e-2,
    0,
    0,
    0,
    8.81e-5,
    2.46e-5,
    1.98e-4,
    9e-10,
    2.72e-5,
    2.25e-6,
    3.68e-5,
    2.64e-6,
    3.01e-5,
    1.38e-7,
    6.60e-6,
    6.10e-8,
    6.10e-7,
    9.7e-8,
    2e-6,
    6.9e-9,
    1.1e-8,
    1e-9,
    4.1e-7,
    1.5e-7,
    2.70e-5,
    3.40e-7,
    9.6e-7,
)
ACTIVE = tuple(z for z in range(1, 29) if K[z])
MODES = {
    SpectrumQuantity.DIFFERENTIAL_FLUENCE: "fluence",
    SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX: "peak",
}
EXPECTED = {(z, m) for z in ACTIVE for m in MODES.values()}


def parameters(year, years, q):
    """Mean cycle, complete years only. Deliberately limited to the control rows."""
    n = 0.0135 * 12 * sum(WOLF[(i - 2020) % 11] for i in range(year, year + years))
    if not 0.01 <= q <= 0.1 or not 1 <= n < 128:
        raise ValueError("Outside the reference scenarios")

    a = 2 ** int(log2(n))
    for count in (a, 2 * a):
        if (count, 0.1) not in ROWS or (q != 0.1 and (count, 0.01) not in ROWS):
            raise ValueError(f"No independent control rows for N={n}, q={q}")

    def row(events):
        high = np.array(ROWS[events, 0.1])
        if q == 0.1:
            return high
        low = np.array(ROWS[events, 0.01])
        return low + (high - low) * ((q - 0.01) / 0.09)

    values = row(a) + log2(n / a) * (row(2 * a) - row(a))
    return n, {"fluence": values[:4], "peak": values[4:]}


def p2(e):
    return e * (e + 1876.0)


def external(z, energy, mode, params):
    """Anchor the upper branch at 30 MeV/u instead of constructing C(z)."""
    d, knee, low, high = params[mode]
    pivot = K[z] * 10**d * (p2(knee) / p2(30)) ** high
    if mode == "peak":
        pivot *= 4 * np.pi
    if z != 1:
        knee /= AQ[z]
        low, high = 1.34 * low**0.57, 1.68 * high**0.62
    above = p2(30) / p2(np.maximum(energy, knee))
    return pivot * above**high * np.maximum(1.0, knee / energy) ** low


def unpack(products):
    spectra = {}
    for product in products:
        s = product.spectrum
        if s.quantity in MODES:
            key = s.species.atomic_number, MODES[s.quantity]
            if key in spectra:
                raise ValueError(f"Duplicate SEP channel {key}")
            spectra[key] = np.asarray(s.x), np.asarray(s.y)
    if spectra.keys() != EXPECTED:
        raise ValueError("Expected protons and 24 positive-abundance ions, both modes")
    return spectra


def load_saved(raw, run):
    data = json.loads(raw)
    if data["scenario"] != asdict(SCENARIOS[run]) or data["version"] != "0.2.1":
        raise ValueError(f"{run}: different archived scenario or version")
    spectra = {}
    for mode in MODES.values():
        tables = [t for t in data["series"] if t["mode"] == mode]
        validate(tables, "peak" if mode == "peak" else "cumulative")
        for t in tables:
            if t["run"] != run:
                raise ValueError("Mixed archives")
            if t["source"] == "sep" and t["depth"] is None:
                spectra[t["z"] or 1, mode] = np.array(t["x"]), np.array(t["y"])
    if spectra.keys() != EXPECTED:
        raise ValueError("Unexpected SEP archive roster")
    return spectra


def check_access(actual, external_values, access, cell, label):
    """Keep strict masks. Resolve cutoff differences in units of one time/MLT cell."""
    if (
        not np.all(np.isfinite(actual))
        or not np.all(np.isfinite(external_values) & (external_values > 0))
        or np.any(actual < 0)
        or not np.array_equal(actual == 0, access == 0)
    ):
        raise ValueError(f"{label}: invalid or unpaired orbital value")
    observed = actual / external_values
    delta = np.abs(observed - access)
    if delta.max() > cell or np.any(observed > 1 + 1e-10):
        raise ValueError(f"{label}: access differs by more than one time/MLT cell")
    den = np.maximum(observed, access)
    relative = np.divide(delta, den, out=np.zeros_like(delta), where=den > 0)
    return dict(
        orbit_error=relative.max(),
        access_delta=delta.max(),
        cell_fraction=delta.max() / cell,
        above_1e_minus9=np.count_nonzero(relative > 1e-9),
    )


def check_run(run, cfg, saved=None):
    mission = cfg.mission
    n, params = parameters(
        mission.launch_year, mission.lifetime_years, mission.sep_exceedance_probability
    )
    products = JointSources(cfg, build_pipeline_source_models(cfg)).sep.products
    source = unpack(products)
    if saved is None:
        saved = unpack(
            apply_ost_geomagnetic_penetration_to_sep_products(
                config=cfg, products=products
            ).products
        )
    fine = mission_grids(4, full_protons=True)
    grids = {z: np.asarray(fine.sep_proton if z == 1 else fine.sep_hze) for z in ACTIVE}
    rigidities = {z: AQ[z] * np.sqrt(p2(e)) / 1000 for z, e in grids.items()}
    nodes = np.unique(np.concatenate(list(rigidities.values())))
    psi = trajectory(
        cfg.orbit, nodes, 120, 24, cfg.kp, months=12 * mission.lifetime_years, uniform_only=True
    )["uniform"].mean(axis=0)
    if (
        not np.isfinite(psi).all()
        or psi.min() < 0
        or psi.max() > 1 + 1e-10
        or np.any(np.diff(psi) < 0)
    ):
        raise ValueError("Invalid mean access")

    radius = R + (cfg.orbit.perigee_altitude_km + cfg.orbit.apogee_altitude_km) / 2
    period = 2 * np.pi * np.sqrt(radius**3 / 398600.4418)
    cell = period / (120 * 24 * 12 * mission.lifetime_years * MONTH)
    rows = []
    for z in ACTIVE:
        e = grids[z]
        access = psi[np.searchsorted(nodes, rigidities[z])]
        for mode in MODES.values():
            label = run, z, mode
            x, values = source[z, mode]
            orbit_x, orbit_y = saved[z, mode]
            if not np.array_equal(x, orbit_x) or not np.array_equal(x, e[::2]):
                raise ValueError(f"{label}: different energy axes")
            ref = external(z, e, mode, params)
            y = ref * access
            rows.append(
                dict(
                    run=run,
                    z=z,
                    symbol=SYMBOL[z],
                    mode=mode,
                    events=n,
                    nodes=len(x),
                    zeros=int(np.count_nonzero(orbit_y == 0)),
                    first_open=x[np.flatnonzero(orbit_y)[0]] if np.any(orbit_y) else None,
                    source_error=check_nodes(ref[::2], values, label),
                    **check_access(orbit_y, ref[::2], access[::2], cell, label),
                    **measure(e, y, x, e),
                )
            )
    return rows


def campaign(output, archive=None):
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for run in SCENARIOS if archive else ORBITS:
        if archive:
            raw = (archive / f"radar_{run}.json").read_bytes()
            result = check_run(run, SCENARIOS[run].config("peak"), load_saved(raw, run))
            digest = sha256(raw).hexdigest()
            for row in result:
                row["archive_sha256"] = digest
        else:
            result = check_run(run, Case(run, "8", "peak").expected())
        print(
            run,
            "max relative",
            max(r["orbit_error"] for r in result),
            "grid change",
            max(r["change"] for r in result),
            flush=True,
        )
        rows.extend(result)
    store_csv(output, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--archive", type=Path, help="Check 14 exports instead of the 24 current orbits"
    )
    args = cli.parse_args()
    campaign(args.output, args.archive)
