"""Stage 4.10.1: verify orbital OST GCR spectra, before any material.

Reconstruct the monthly source and two charge-dependent visibility histories
on the archived nodes. Also sample the refined source grid and the actual
COSRAD energies. No COSRAD value enters the reference calculation.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np

from radar.core.types import SolarActivityLevel
from radar.shielding.mission_grids import mission_grids
from scripts.check_ost_gcr_m1 import AKL, CYCLES, IONS, check_tables, nek_coefficients
from scripts.check_zh_m2 import MONTH, trajectory
from scripts.compare_spectra410 import EXTRA, store_csv
from scripts.run_comparison410 import SCENARIOS, validate

WOLF = CYCLES[SolarActivityLevel.MEAN]
SINGLE = {2: 4, 6: 12, 7: 14, 8: 16, 10: 20, 18: 40}
MODES = ("peak", "fluence")


def rigidity(ion, energy, single=False):
    ratio = SINGLE[ion.z] if single else ion.a / ion.z
    return np.sqrt(energy * (energy + 1876.0)) * ratio / 1000


def lagged_years(ion, energy, month, parity, w16):
    """Use the V.8 delay; only resolve ambiguous year boundaries in scalar arithmetic."""
    r = rigidity(ion, energy)
    tau = parity * ((w16 - min(WOLF)) / max(WOLF)) ** 0.2
    delay = ((1 + tau) * 16.5 / r**0.1 + (1 - tau) * 7.5 / r**0.45) / 2
    t = month + 0.5 - delay
    # Guard nodes can be adjacent floats. Preserve the declared binary64
    # operation order at a discontinuity; do not fuzz the year or drop a side.
    ii, jj = np.nonzero(np.abs(t - 12 * np.rint(t / 12)) < 1e-10)
    for i, j in zip(ii, jj, strict=True):
        e = float(energy[j])
        rho = (ion.a / ion.z) * sqrt(e**2 + 2 * e * 938.0) / 1000.0
        a, b = 16.5 * rho**-0.1, 7.5 * rho**-0.45
        f = ((float(w16[i, 0]) - min(WOLF)) / max(WOLF)) ** 0.2
        t[i, j] = i + 0.5 - (0.5 * (a + b) + 0.5 * (a - b) * f * parity[i, 0])
    return np.floor(t / 12).astype(int)


def history(ion, grid, year, years):
    """Independent Appendix V in log space. Calendar origin: Jan 2020, cycle 25."""
    e = grid[None, :]
    month = np.arange(12 * years)[:, None]
    absolute = month + 12 * (year - 2020)
    cycles, m = np.divmod(absolute, 132)
    parity = np.where(cycles % 2, 1, -1)
    w = np.asarray(WOLF)
    current, w16 = w[m // 12], w[(m - 16) // 12]
    lag = lagged_years(ion, grid, month, parity, w16)
    delayed = w[(lag + year - 2020) % 11]
    r = rigidity(ion, e)
    beta = np.sqrt(e * (e + 1876.0)) / (e + 938.0)
    drift = parity * np.where(m // 12 < WOLF.index(w.max()), 1, -1)
    polarity = drift * (1 - ((current - w.min()) / np.ptp(w)) ** 2.7)
    r0 = 0.28 * delayed**0.09 + 0.0004 * delayed**1.45
    u = beta * r / r0
    delta = 5.5 + 1.13 * polarity * u * np.exp(-u)
    jacobian = (ion.a / ion.z) / (1000 * beta)
    main = (
        4
        * np.pi
        * ion.c
        / 10000
        * jacobian
        * np.exp(ion.alpha * np.log(beta) - ion.gamma * np.log(r) - delta * np.log1p(r0 / r**1.15))
    )
    ac, bc, ag, bg = nek_coefficients(ion.z)
    nek = ac * np.exp(bc * current - (ag - bg * current) * np.log(e))
    t = (np.minimum(m, 131 - m) + 0.5) / 12
    akl = AKL.get(ion.z, 0.0) * np.exp(-0.08 * t**2.5 - (0.15 - 0.000045 * t**4.6) * e)
    return main, nek, akl


def reduce_components(rates, mode):
    """Attribute a peak to the contributions in the *same* maximizing month."""
    if mode == "fluence":
        return np.array([a.sum(axis=0) * MONTH for a in rates])
    if mode != "peak":
        raise ValueError(mode)
    winner = np.argmax(sum(rates), axis=0)
    return np.array([a[winner, np.arange(len(winner))] for a in rates])


def check_nodes(expected, actual, label):
    if (
        expected.shape != actual.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
        or np.minimum(actual, expected).min() < 0
        or not np.array_equal(expected == 0, actual == 0)
    ):
        raise ValueError(f"{label}: invalid data or unpaired zero")
    den = np.maximum(expected, actual)
    error = np.divide(abs(expected - actual), den, out=np.zeros_like(den), where=den > 0)
    j = error.argmax()
    if error[j] > 1e-9:
        raise ValueError(f"{label}: node {j}, {actual[j]} vs {expected[j]}, rel={error[j]}")
    return float(error[j])


def bin_areas(e, y, knots):
    """Trapezoid areas on each original interval, including both sides of annual jumps."""
    i = np.searchsorted(e, knots)
    if np.any(i >= len(e)) or not np.array_equal(e[i], knots):
        raise ValueError("Missing integration nodes")
    f = y[i]
    return np.diff(knots) * (f[1:] + f[:-1]) / 2


def measure(grid, spectrum, original, refined, row=None, flags=None):
    a = bin_areas(grid, spectrum, original)
    b = bin_areas(grid, spectrum, refined)
    indices = np.searchsorted(refined, original)
    if (
        original[0] != refined[0]
        or original[-1] != refined[-1]
        or not np.array_equal(refined[indices], original)
    ):
        raise ValueError("Non-nested source grids")
    grouped = np.add.reduceat(b, indices[:-1])
    delta = abs(a - grouped)
    total = b.sum()
    if not np.array_equal(a == 0, grouped == 0):
        raise ValueError(f"{row}: one-sided zero under refinement")
    changed = np.flatnonzero((grouped > 0) & (delta >= 0.01 * grouped))
    if flags is not None:
        for j in changed:
            flags.append(
                dict(
                    **row,
                    lo=original[j],
                    hi=original[j + 1],
                    base=a[j],
                    refined=grouped[j],
                    relative=delta[j] / grouped[j],
                    share=delta[j] / total,
                )
            )
    counts = dict(nonzero_bins=np.count_nonzero(grouped), flagged=len(changed))
    if not total:
        if a.any():
            raise ValueError("Lost a nonzero spectrum under refinement")
        return dict(**counts, integral=0.0, change=None, absolute_change=None)
    return dict(
        **counts,
        integral=a.sum(),
        change=abs(a.sum() - total) / total,
        absolute_change=delta.sum() / total,
    )


def load_spectra(folder, run, hashes):
    path = folder / f"radar_{run}.json"
    raw = path.read_bytes()
    hashes[path.name] = sha256(raw).hexdigest()
    data = json.loads(raw)
    if data["scenario"] != asdict(SCENARIOS[run]) or data["version"] != "0.2.1":
        raise ValueError(f"{run}: different scenario or operator")
    saved = {}
    for mode in MODES:
        batch = [r for r in data["series"] if r["mode"] == mode]
        validate(batch, "peak" if mode == "peak" else "cumulative")
        for r in batch:
            if r["run"] != run:
                raise ValueError(f"{run}: mixed archives")
            if r["source"] == "gcr" and r["depth"] is None:
                z = r["z"] or 1
                saved[z, mode] = np.asarray(r["x"]), np.asarray(r["y"])
    for z in range(1, 93):
        if not np.array_equal(saved[z, "peak"][0], saved[z, "fluence"][0]):
            raise ValueError(f"{run}: different energy axes at Z={z}")
    return saved


def check_run(run, saved, refs, dat, flags):
    case = SCENARIOS[run]
    cfg = case.config("peak")
    fine = mission_grids(4, full_protons=True)
    grids, ratios = {}, []
    for ion in IONS:
        z = ion.z
        native = saved[z, "peak"][0]
        refined = np.union1d(native, fine.gcr_proton if z == 1 else fine.gcr_base)
        if not (native[0] == refined[0] == 1.0 and native[-1] == refined[-1]):
            raise ValueError(f"{run} Z={z}: different energy support")
        e = np.union1d(refined, refs[z, "peak"][0]) if refs else refined
        grids[z] = native, refined, e
        ratios.append(rigidity(ion, e))
        if z in SINGLE:
            ratios.append(rigidity(ion, e, True))
    nodes = np.unique(np.concatenate(ratios))
    access = trajectory(cfg.orbit, nodes, 120, 24, months=12 * case.years, uniform_only=True)[
        "uniform"
    ]
    if not np.isfinite(access).all() or access.min() < 0 or access.max() > 1 + 1e-10:
        raise ValueError("Invalid monthly penetration")
    checks, comparisons = [], []
    for ion in IONS:
        z = ion.z
        native, refined, e = grids[z]
        main, nek, akl = history(ion, e, case.year, case.years)
        normal = access[:, np.searchsorted(nodes, rigidity(ion, e))]
        singly = (
            access[:, np.searchsorted(nodes, rigidity(ion, e, True))] if z in SINGLE else normal
        )
        rates = main * normal, nek * normal, akl * singly
        ix = np.searchsorted(e, native)
        for mode in MODES:
            details = reduce_components(rates, mode)
            total = details.sum(axis=0)
            y = saved[z, mode][1]
            diff = check_nodes(total[ix], y, (run, z, mode))
            integrals = [bin_areas(e, v, native).sum() for v in details]
            row = dict(run=run, z=z, symbol=ion.symbol, mode=mode)
            checks.append(
                dict(
                    **row,
                    nodes=len(native),
                    zeros=int((y == 0).sum()),
                    max_relative=diff,
                    main=integrals[0],
                    nek=integrals[1],
                    akl=integrals[2],
                    **measure(e, total, native, refined, row, flags),
                )
            )
            if refs:
                x, archive = refs[z, mode]
                j = np.searchsorted(e, x)
                if not np.array_equal(e[j], x):
                    raise ValueError("Missing comparison energies")
                comparisons.extend(
                    experiments(
                        row,
                        ion,
                        x,
                        archive,
                        dat[z - 1],
                        [v[:, j] for v in (main, nek, akl)],
                        normal[:, j],
                        singly[:, j],
                        access[:, -1:],
                    )
                )
    return checks, comparisons


def experiments(row, ion, e, archive, dat, sources, normal, singly, sky):
    """Fixed calendar. Swap table V.1, the V.2 roster or magnetic access only in diagnostics."""
    main, nek, akl = sources
    factor = 1.0 if not ion.c else dat[1] / ion.c * rigidity(ion, e) ** (ion.gamma - dat[2])
    short = np.zeros_like(nek) if ion.z in (27, 28) else nek
    cases = (
        ("radar", main, nek, normal, singly),
        ("no_cutoff", main, nek, sky, sky),
        ("z26", main, short, normal, singly),
        ("dat", main * factor, nek, normal, singly),
        ("dat_z26", main * factor, short, normal, singly),
        ("dat_z26_no_cutoff", main * factor, short, sky, sky),
    )
    ref = np.diff(e) * (archive[:-1] + archive[1:]) / 2
    for name, primary, extra, p, a in cases:
        parts = reduce_components((primary * p, extra * p, akl * a), row["mode"])
        y = parts.sum(axis=0)
        counts = np.diff(e) * (y[:-1] + y[1:]) / 2
        dist = None
        if ref.sum() and counts.sum():
            dist = abs(counts / counts.sum() - ref / ref.sum()).sum() / 2
        yield dict(
            **row,
            trial=name,
            radar_1=y[0],
            archive_1=archive[0],
            external_max_1=(primary[:, 0] + extra[:, 0] + akl[:, 0]).max(),
            main_1=parts[0, 0],
            nek_1=parts[1, 0],
            akl_1=parts[2, 0],
            sample_integral=counts.sum(),
            archive_integral=ref.sum(),
            ratio=counts.sum() / ref.sum() if ref.sum() else None,
            distance=dist,
            only_archive=int(((y == 0) & (archive > 0)).sum()),
            only_model=int(((y > 0) & (archive == 0)).sum()),
        )


def read_references(raw):
    refs = {name: {} for name in SCENARIOS if name.startswith("K46_") or name in EXTRA.values()}
    for r in json.loads(raw)["series"]:
        if r["source"] != "gcr" or r["depth"] is not None or r["mode"] not in MODES:
            continue
        name = EXTRA.get(r["run"], r["run"].removeprefix("capture_"))
        z = r["z"] or 1
        mode = r["mode"]
        x, y = np.array(r["x"]), np.array(r["y"])
        unit = "MeV" if z == 1 else "MeV/nucleon"
        time = "*s" if mode == "peak" else ""
        if (
            r["column"] != z + 1
            or r["x_unit"] != unit
            or r["file"] != ("gfxm.txt" if mode == "peak" else "gfn.txt")
            or r["kind"] != ("proton" if z == 1 else "ion")
            or r["y_unit"] != f"1/(({unit})*cm2{time})"
            or x.shape != (50,)
            or y.shape != x.shape
            or x[0] != 1
            or x[-1] != 79400
            or not np.all(np.diff(x) > 0)
            or not np.isfinite(y).all()
            or y.min() < 0
            or (z, mode) in refs[name]
        ):
            raise ValueError(f"{name} Z={z} {mode}: invalid comparison column")
        refs[name][z, mode] = x, y
    for name, series in refs.items():
        if set(series) != {(z, mode) for z in range(1, 93) for mode in MODES}:
            raise ValueError(f"{name}: wrong GCR roster")
    return refs


def unmodulated(ion, e):
    """V.1 before modulation. An upper bound, not a fourth component."""
    beta = np.sqrt(e * (e + 1876.0)) / (e + 938.0)
    return (
        4
        * np.pi
        * 1e-7
        * ion.c
        * ion.a
        / ion.z
        * beta ** (ion.alpha - 1)
        / rigidity(ion, e) ** ion.gamma
    )


def peak_bound(ion):
    """E=1, C through Ni. Maximize over 0<Q<=Z, the G.1 mean cycle and any access."""
    if not 6 <= ion.z <= 28:
        raise ValueError("This V.2 bound is for Z=6..28")
    r0 = 0.28 * min(WOLF) ** 0.09 + 0.0004 * min(WOLF) ** 1.45
    main = unmodulated(ion, 1.0) * (1 + r0 / rigidity(ion, 1.0) ** 1.15) ** (-5.5 + 1.13 / np.e)
    # log(NEK) increases in W and is convex in Q at the highest W.
    nek = max(
        0.00023 * np.exp(-0.18 * q + 0.0164 * np.exp(0.05 * q) * max(WOLF)) for q in (0, ion.z)
    )
    return main + nek + AKL.get(ion.z, 0.0)


def fingerprints(refs, dat):
    """Test the V.2 break at 1 MeV/u and the Co/Zn ratio without a fitted scale."""
    rows = []
    co, zn = IONS[26], IONS[29]
    alternative = co._replace(c=dat[26, 1], gamma=dat[26, 2])
    for run, columns in refs.items():
        for mode in MODES:
            x, cobalt = columns[27, mode]
            grid, zinc = columns[30, mode]
            if not np.array_equal(grid, x):
                raise ValueError("Unmatched Co/Zn axes")
            positive = (cobalt > 0) & (zinc > 0)
            e = x[positive]
            observed = cobalt[positive] / zinc[positive]
            ca = columns[20, mode][1][0]
            row = dict(
                run=run,
                mode=mode,
                positive=len(e),
                co_ca=cobalt[0] / ca if ca else None,
                ni_ca=columns[28, mode][1][0] / ca if ca else None,
            )
            for name, ion in (("ost", co), ("dat", alternative)):
                double_ratio = observed * unmodulated(zn, e) / unmodulated(ion, e)
                row[name + "_min"] = double_ratio.min() if len(e) else None
                row[name + "_max"] = double_ratio.max() if len(e) else None
            rows.append(row)
    return rows


def edge_check(run, saved):
    """Fixed orbit: split native energy cells only, preserving annual guard endpoints."""
    case = SCENARIOS[run]
    if case.years != 1:
        raise ValueError("This dense control is limited to the two one-year equatorial cases")
    grids, requests = {}, []
    for ion in IONS:
        if not ion.c:
            continue
        x = saved[ion.z, "peak"][0]
        lo, hi = x[:-1], x[1:]
        e = np.geomspace(lo, hi, 65, axis=1)
        # Do not place artificial samples between binary64 guard neighbours.
        guards = hi - lo < 1e-12 * lo
        e[guards, :-1] = lo[guards, None]
        if (np.diff(e) < 0).any():
            raise ValueError("Unordered subintervals")
        grids[ion.z] = e
        requests.append(rigidity(ion, e.ravel()))
        if ion.z in SINGLE:
            requests.append(rigidity(ion, e.ravel(), True))
    nodes = np.unique(np.concatenate(requests))
    visibility = trajectory(
        case.config("peak").orbit, nodes, 120, 24, months=12, uniform_only=True
    )["uniform"]
    for ion in IONS:
        z = ion.z
        if not ion.c:
            continue
        e = grids[z]
        main, nek, akl = history(ion, e.ravel(), case.year, 1)
        normal = visibility[:, np.searchsorted(nodes, rigidity(ion, e.ravel()))]
        singly = normal
        if z in SINGLE:
            singly = visibility[:, np.searchsorted(nodes, rigidity(ion, e.ravel(), True))]
        rates = main * normal, nek * normal, akl * singly
        # The selection uses only native endpoint access, never the dense answers.
        mask = np.zeros(len(e), dtype=bool)
        for access in (normal, singly):
            v = access.reshape(12, *e.shape)
            low, high = v[:, :, 0], v[:, :, -1]
            mask |= np.any(((low == 0) & (high > 0)) | (high - low >= 0.01), axis=0)
        for mode in MODES:
            y = reduce_components(rates, mode).sum(axis=0).reshape(e.shape)
            check_nodes(np.r_[y[:, 0], y[-1, -1]], saved[z, mode][1], (run, z, mode))
            areas = {}
            for n in (1, 2, 8, 32, 64):
                x, f = e[:, :: 64 // n], y[:, :: 64 // n]
                areas[n] = (np.diff(x) * (f[:, 1:] + f[:, :-1]) / 2).sum(axis=1)
            ref = areas[64]
            if not ref.sum():
                raise ValueError("Unexpected completely closed spectrum")
            for name, a in (
                ("native", areas[1]),
                ("uniform2", areas[2]),
                ("local8", np.where(mask, areas[8], areas[1])),
                ("uniform32", areas[32]),
            ):
                delta = abs(a - ref)
                j = delta.argmax()
                yield dict(
                    run=run,
                    mode=mode,
                    z=z,
                    symbol=ion.symbol,
                    trial=name,
                    selected=mask.sum(),
                    intervals=len(mask),
                    change=abs(a.sum() / ref.sum() - 1),
                    absolute_change=delta.sum() / ref.sum(),
                    lo=e[j, 0],
                    hi=e[j, -1],
                    value=a[j],
                    dense=ref[j],
                    share=delta[j] / ref.sum(),
                )


def campaign(folder, table, output):
    if output.exists():
        raise FileExistsError(output)
    check_tables()
    raw = (folder / "cosrad.json").read_bytes()
    refs = read_references(raw)
    hashes = {
        "cosrad.json": sha256(raw).hexdigest(),
        table.name: sha256(table.read_bytes()).hexdigest(),
    }
    dat = np.loadtxt(table)
    if (
        dat.shape != (92, 4)
        or not np.isfinite(dat).all()
        or not np.all(dat[:28, 1:3] > 0)
        or not np.array_equal(dat[:, [0, 3]], [(p.a, p.alpha) for p in IONS])
        or not np.array_equal(dat[28:], [p[2:] for p in IONS[28:]])
    ):
        raise ValueError("Unexpected alternative A, alpha or rows after Ni")
    checks, comparisons, flags = [], [], []
    edge_rows = []
    for run in SCENARIOS:
        saved = load_spectra(folder, run, hashes)
        rows, trials = check_run(run, saved, refs.get(run), dat, flags)
        if run in ("EQ1600", "EQ35786"):
            edge_rows.extend(edge_check(run, saved))
        print(
            run,
            "nodes",
            sum(r["nodes"] for r in rows),
            "max relative",
            max(r["max_relative"] for r in rows),
            "grid change",
            max(r["change"] or 0 for r in rows),
            flush=True,
        )
        checks.extend(rows)
        comparisons.extend(trials)
    output.mkdir(exist_ok=False)
    store_csv(output / "orbital.csv", checks)
    store_csv(output / "comparison.csv", comparisons)
    store_csv(output / "channels.csv", flags)
    store_csv(output / "edges.csv", edge_rows)
    store_csv(output / "fingerprints.csv", fingerprints(refs, dat))
    store_csv(output / "bounds.csv", bounds(refs))
    store_csv(output / "inputs.csv", [dict(file=f, sha256=v) for f, v in hashes.items()])


def bounds(refs):
    rows = []
    for run, columns in refs.items():
        for ion in IONS[5:28]:
            limit = peak_bound(ion)
            peak = columns[ion.z, "peak"][1][0]
            rows.append(
                dict(
                    run=run,
                    z=ion.z,
                    symbol=ion.symbol,
                    peak_1=peak,
                    upper_1=limit,
                    archive_over_upper=peak / limit,
                )
            )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("table", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    campaign(args.folder, args.table, args.output)
