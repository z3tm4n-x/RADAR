"""M3: audit the refined IRENE Mean mission, separately from the live reducers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import fsum
from pathlib import Path

import numpy as np

from radar.erb import irene as model
from radar.erb.irene_cli import run_irene
from radar.erb.irene_mission import mission_blocks
from radar.erb.irene_replay import IreneBlockReplay, _APPROVED_SHA256
from radar.report_io import write_new_json_report
from scripts import check_irene_full as full
from scripts.stage45_erb_inputs import AP9_INDEX, ORBITS, _read


def compare(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    if (a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(a < 0) or np.any(b < 0) or np.any((a > 0) != (b > 0))):
        raise ValueError("Invalid values, channel count or inconsistent zeros.")
    use = b > 0
    error = float(np.max(np.abs(a[use] - b[use]) / b[use], initial=0.))
    if error > 1e-11:
        raise ValueError(f"IRENE independent reduction differs: {error}")
    return dict(max_relative=error, positive=int(use.sum()), zeros=int((~use).sum()))


def reduce_rows(knots, grid, values, dt=None):
    """Convex sum at simultaneous rows for peak; integrate native knots before interpolation."""
    x = np.asarray(knots)
    idx = np.clip(np.searchsorted(x, grid), 1, len(x)-1)
    w = (np.asarray(grid) - x[idx-1]) / (x[idx] - x[idx-1])
    if not np.all((0 <= w) & (w <= 1)):
        raise ValueError("No extrapolation.")
    peak = ((1-w) * values[:, idx-1] + w * values[:, idx]).max(axis=0)
    if dt is None:
        return peak, None
    if dt.shape != (len(values),) or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Invalid native row weights.")
    integral = [fsum(dt * col) for col in values.T]
    return peak, np.interp(grid, x, integral)


def native(home, positions, archive, dt=None):
    pair = run_irene(positions, model.AP9_KNOTS_MEV, model.AE9_KNOTS_MEV, home=home, workers=2)
    result = {}
    for (sp, (knots, grid)), data in zip(full.SPECIES.items(), pair, strict=True):
        expected = archive[sp]
        if (data.flux_sha256 != expected["flux_sha256"]
                or data.adiabat_sha256 != expected["adiabat_sha256"]):
            raise ValueError(f"{sp}: IRENE files differ from recorded SHA-256.")
        peak, fluence = reduce_rows(knots, grid, data.flux, dt)
        record = dict(rows=len(positions), diagnostics=data.diagnostics(),
                      flux=data.flux_sha256, adiabat=data.adiabat_sha256)
        if dt is None:
            record["peak"] = peak
        else:
            if data.diagnostics() != expected["diagnostics"]:
                raise ValueError("Native Lm diagnostics differ.")
            record.update(peak=compare(peak, expected["peak"]),
                          fluence=compare(fluence, expected["fluence"]))
        result[sp] = record
    return result


def probe_times(times, winners, duration):
    """Use global row indices, not the mission reducer's rolling brackets."""
    nodes = set()
    for day in range(1, int(duration // 86400) + 2):
        for t in (day*86400 - .5, day*86400 + .5):
            if t < duration:
                nodes.add(t)
    count = len(nodes)
    for i in winners:
        center = times[i]
        for edge in (times[i-1] if i else 0., times[i+1] if i+1 < len(times) else duration):
            nodes.update(center + (edge - center) * (k/8) for k in range(1, 8))
    return np.array(sorted(nodes)), count


def audit(folder, home, name, pool):
    cfg, epoch, duration = full._setup(name)
    replay = IreneBlockReplay(folder / "validation/s46_irene_blocks_v3.json", _APPROVED_SHA256)
    case = replay.open(replace(cfg, irene_full_mission=True), model.IreneMissionErbModel.version)
    matrix = _read(folder / "irene_43_matrix_v3.json", AP9_INDEX)
    target = _read(folder / f"irene_43_{name}_2_v3.json", matrix["runs"][name+"2"], canonical=True)
    records, tracks, lengths, winners = {}, [], [], set()
    n = 0
    right = gap = 0.
    parents = mission_blocks(cfg.orbit, epoch, duration)
    for i, (parent, part) in enumerate(zip(parents, case.blocks, strict=True)):
        block = full._refine(cfg.orbit, epoch, parent)
        if full._key(name, 2, i, block) != part["key"]:
            raise ValueError(f"{name}/{i}: wrong trajectory or weights.")
        dt = block.seconds
        t = (block.positions[:, 0] - epoch) * 86400
        gap = max(gap, float(np.max(np.abs(t - dt/2 - np.r_[right, t[:-1] + dt[:-1]/2]))))
        right = t[-1] + dt[-1]/2
        tracks.append(t)
        lengths.append(fsum(dt))
        winners.update(n+j for pairs in part["peak_rows"].values() for _, j in pairs)
        n += len(dt)
        if i in (0, len(case.blocks)-1):
            print(name, i, len(dt), flush=True)
            records[i] = pool.submit(native, home, block.positions, part, dt)
    if max(abs(right-duration), gap) > 1e-5 or abs(fsum(lengths)-duration) > 1e-6:
        raise ValueError(f"{name}: gap or wrong mission duration.")
    instants, utc = probe_times(np.concatenate(tracks), winners, duration)
    case.check_count(len(tracks), len(instants))
    positions = model._positions_at_seconds(cfg.orbit, epoch, instants)
    extra = pool.submit(native, home, positions, case.probes)
    stats = dict(blocks=len(tracks), rows=n, duration_s=fsum(lengths), max_gap_s=gap,
                 final_cell_s=float(dt[-1]), utc=utc, probes=len(instants))

    def finish():
        stats["native"] = {str(i): job.result() for i, job in records.items()}
        probe = extra.result()
        stats["probes_native"] = probe
        for sp in full.SPECIES:
            parts = [block[sp] for block in case.blocks]
            peak = np.maximum(np.max([p["peak"] for p in parts], axis=0), probe[sp].pop("peak"))
            fluence = np.array([fsum(col) for col in zip(*(p["fluence"] for p in parts), strict=True)])
            stats[sp] = {key: compare(values, target["spectra"][sp + " " + key]["y"])
                         for key, values in (("maximum_flux", peak), ("mission_fluence", fluence),
                                             ("mean_flux", fluence/duration))}
        print(name, "passed", flush=True)
        return stats
    return finish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path)
    parser.add_argument("--folder", default=Path("outputs"), type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = {name: audit(args.folder, args.home.resolve(), name, pool) for name in ORBITS}
        write_new_json_report(args.output, {name: check() for name, check in checks.items()})


if __name__ == "__main__":
    main()
