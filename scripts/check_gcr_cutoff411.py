"""Audit the local GCR band integrals flagged in 4.10.1 (not a flight model).

Keep the orbit, monthly reductions and original energy endpoints fixed.
Separate energy subdivision from orbit and local-time sampling. No COSRAD samples
or observed reference errors are used to choose a stopping level.
"""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts import check_gcr_orbit410 as source
from scripts.compare_spectra410 import store_csv

LEVELS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
MAX_TRIAL = 512  # reserve the last two levels solely for reference checks
DEEP_LEVELS = LEVELS + (4096, 8192, 16384, 32768)


def read_flags(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))
    groups = {}
    seen = set()
    for r in rows:
        run, z = r["run"], int(r["z"])
        low, high = float(r["lo"]), float(r["hi"])
        key = (run, z, low, high, r["mode"])
        if (key in seen or run not in source.SCENARIOS or r["mode"] not in source.MODES
                or not 0 < low < high or not np.isfinite(high)):
            raise ValueError(f"Invalid or duplicate interval: {key}")
        seen.add(key)
        groups.setdefault(run, {}).setdefault((z, low, high), []).append(r)
    if not groups:
        raise ValueError("No flagged GCR intervals")
    return groups


def choose(areas):
    """Stop only after two successive small changes. Never look at the reference."""
    for k in range(3, len(LEVELS)):
        if LEVELS[k] > MAX_TRIAL:
            break
        if max(abs(areas[k] - areas[k - 1]), abs(areas[k - 1] - areas[k - 2])) < 0.001 * areas[k]:
            return k, True
    return LEVELS.index(MAX_TRIAL), False


def integrate(energy, rates, levels=LEVELS):
    if (rates.shape != energy.shape or not np.isfinite(rates).all() or np.any(rates < 0)
            or np.any(np.diff(energy) <= 0) or not np.isfinite(energy).all()
            or energy.shape[-1] != levels[-1] + 1):
        raise ValueError("Invalid local energy grid or spectrum")
    values = []
    for n in levels:
        stride = levels[-1] // n
        y = rates[:, ::stride]
        values.append((np.diff(energy[:, ::stride]) * (y[:, 1:] + y[:, :-1]) / 2).sum(axis=1))
    areas = np.column_stack(values)
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Nonpositive integral in a previously positive band")
    return areas


def nodes_for_bands(lo, hi, spacing, panels=LEVELS[-1]):
    """Keep both original endpoints, including those next to annual jumps."""
    if spacing == "log":
        return np.geomspace(lo, hi, panels + 1, axis=1)
    if spacing != "cosine":
        raise ValueError("Unknown sampling rule")
    t = np.sin(np.linspace(0, np.pi / 2, panels + 1)) ** 2
    e = lo[:, None] + (hi - lo)[:, None] * t
    e[:, -1] = hi
    return e


def reconstruct(run, groups, saved, spacing, panels, steps=120, hours=24):
    case = source.SCENARIOS[run]
    ions = {ion.z: ion for ion in source.IONS if ion.c}
    by_z = {}
    for z, low, high in groups:
        if z not in ions:
            raise ValueError(f"Invalid ion Z={z}")
        x = saved[z, "peak"][0]
        j = np.searchsorted(x, low)
        if j + 1 >= len(x) or x[j] != low or x[j + 1] != high:
            raise ValueError(f"Not an original interval: {run}, Z={z}, {low}–{high}")
        by_z.setdefault(z, []).append(j)
    grids, requests = {}, []
    for z, indices in by_z.items():
        x = saved[z, "peak"][0]
        e = nodes_for_bands(x[indices], x[np.array(indices) + 1], spacing, panels)
        grids[z] = e
        requests.append(source.rigidity(ions[z], e.ravel()))
        if z in source.SINGLE:
            requests.append(source.rigidity(ions[z], e.ravel(), True))
    nodes = np.unique(np.concatenate(requests))
    visibility = source.trajectory(
        case.config("peak").orbit, nodes, steps, hours, months=12 * case.years, uniform_only=True,
    )["uniform"]
    for z, energy in grids.items():
        ion = ions[z]
        main, nek, akl = source.history(ion, energy.ravel(), case.year, case.years)
        normal = visibility[:, np.searchsorted(nodes, source.rigidity(ion, energy.ravel()))]
        singly = normal
        if z in source.SINGLE:
            singly = visibility[:, np.searchsorted(nodes, source.rigidity(ion, energy.ravel(), True))]
        rates = main * normal, nek * normal, akl * singly
        for mode in source.MODES:
            y = source.reduce_components(rates, mode).sum(axis=0).reshape(energy.shape)
            yield ion, mode, np.array(by_z[z]), energy, y


def scan(run, groups, saved, spacing, levels=LEVELS):
    for ion, mode, indices, energy, y in reconstruct(run, groups, saved, spacing, levels[-1]):
        z = ion.z
        original = saved[z, mode][1]
        for side, column in ((0, 0), (1, -1)):
            source.check_nodes(original[indices + side], y[:, column], (run, z, mode))
        for x, areas in zip(energy, integrate(energy, y, levels), strict=True):
            for flag in groups[z, x[0], x[-1]]:
                if flag["mode"] != mode:
                    continue
                if not np.isclose(areas[0], float(flag["base"]), rtol=2e-9, atol=0):
                    raise ValueError("Archived and reconstructed band do not agree")
                k, stable = choose(areas)
                yield dict(
                    run=run, mode=mode, z=z, symbol=ion.symbol, lo=x[0], hi=x[-1],
                    panels=LEVELS[k], stable=stable, selected=areas[k],
                    **{f"n{n}": a for n, a in zip(levels, areas, strict=True)},
                )


def band_key(row):
    return row["z"], row["lo"], row["hi"], row["mode"]


def compare(run, groups, saved):
    """Check all bands on both grids; independently resolve the difficult tail."""
    cosine = list(scan(run, groups, saved, "cosine"))
    log = {band_key(r): r for r in scan(run, groups, saved, "log")}
    difficult = {}
    for row in cosine:
        key = band_key(row)
        other = log[key]
        ref = row["n2048"]
        if (not row["stable"] or abs(other["n2048"] / ref - 1) >= 0.001
                or abs(row["selected"] / ref - 1) >= 0.001):
            difficult[key[:3]] = groups[key[:3]]
    deep = {}
    if difficult:
        deep = {band_key(r): r for r in scan(run, difficult, saved, "log", DEEP_LEVELS)}
    for row in cosine:
        key = band_key(row)
        other = log[key]
        extra = deep.get(key)
        ref = extra["n32768"] if extra else row["n2048"]
        previous = extra["n16384"] if extra else row["n1024"]
        yield dict(
            **row, log512=other["n512"], log2048=other["n2048"],
            reference=ref, reference_grid="log32768" if extra else "cosine2048",
            reference_change=abs(previous / ref - 1),
            native_error=abs(row["n1"] / ref - 1),
            selected_error=abs(row["selected"] / ref - 1),
        )


def time_check(run, groups, saved):
    """Fixed energy quadrature. A different orbit sample can close a band."""
    rows = {}
    for steps, hours in (
        (120, 24), (240, 24), (120, 48), (240, 48), (240, 96), (480, 96), (240, 192),
    ):
        for ion, mode, _, x, y in reconstruct(run, groups, saved, "cosine", 512, steps, hours):
            if np.any(y < 0) or not np.isfinite(y).all() or np.any(np.diff(x) <= 0):
                raise ValueError("Invalid sampled spectrum")
            areas = (np.diff(x) * (y[:, 1:] + y[:, :-1]) / 2).sum(axis=1)
            for e, value in zip(x, areas, strict=True):
                key = (ion.z, e[0], e[-1])
                if any(r["mode"] == mode for r in groups[key]):
                    row = rows.setdefault((*key, mode), dict(
                        run=run, mode=mode, z=ion.z, symbol=ion.symbol, lo=e[0], hi=e[-1],
                    ))
                    row[f"s{steps}_h{hours}"] = value
    return list(rows.values())


def campaign(archive, audit, output, *, time_only=False):
    if output.exists():
        raise FileExistsError(output)
    source.check_tables()
    flags = audit / "channels.csv"
    groups = read_flags(flags)
    with (audit / "inputs.csv").open(encoding="utf-8-sig", newline="") as stream:
        expected = {r["file"]: r["sha256"] for r in csv.DictReader(stream, delimiter=";")}
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (flags, audit / "inputs.csv")}
    results = []
    for run in sorted(groups):
        if time_only and run not in ("EQ1600", "EQ35786"):
            continue
        saved = source.load_spectra(archive, run, hashes)
        name = f"radar_{run}.json"
        if hashes[name] != expected[name]:
            raise ValueError(f"{run}: archive changed")
        rows = time_check(run, groups[run], saved) if time_only else list(compare(run, groups[run], saved))
        if len(rows) != sum(map(len, groups[run].values())):
            raise ValueError(f"{run}: missing output")
        print(run, len(rows), flush=True)
        results.extend(rows)
    if not results:
        raise ValueError("No matching intervals")
    output.mkdir(parents=True, exist_ok=False)
    store_csv(output / "inputs.csv", [dict(file=f, sha256=h) for f, h in hashes.items()])
    store_csv(output / ("sampling.csv" if time_only else "bands.csv"), results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("audit", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--time-only", action="store_true", help="equatorial controls, fixed energy grid")
    args = cli.parse_args()
    campaign(args.archive, args.audit, args.output, time_only=args.time_only)
