"""Stage 4.9 experiment only: regroup time cells, never skip revolutions."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from math import ceil, fsum, isclose
from pathlib import Path
from time import monotonic

import numpy as np

from radar.erb import irene as model
from radar.erb.irene_cache import Block, block_entry, read_blocks, write_blocks
from radar.erb.irene_cli import run_irene, verify_installation
from radar.erb.irene_mission import cell_widths
from radar.erb.workers import ordered_pairs
from radar.report_io import write_new_json_report
from scripts.check_irene_full import SPECIES, _setup, _signature

SCHEMA = "radar.irene.mean.grouped.v1"
OFFSET = 0.5


def grid(orbit, seconds, factor):
    """Relative to scale=2. Keep the short last group and clip the mission tail."""
    if factor not in (2, 4, 8, 16) or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid grouping or mission length.")
    base = cell_widths(orbit)
    widths = np.add.reduceat(base, np.arange(0, len(base), factor // 2))
    period = model._period(orbit)
    step = period / int(widths.sum())
    turns = np.arange(ceil(seconds / period), dtype=np.int64)
    starts = np.cumsum(widths) - widths
    left = (turns[:, None] * widths.sum() + starts).ravel() * step
    n = np.searchsorted(left, seconds)
    left = left[:n]
    dt = np.minimum(np.tile(widths, len(turns))[:n] * step, seconds - left)
    if (
        not len(dt)
        or not np.all(dt > 0)
        or not np.allclose(left + dt, np.r_[left[1:], seconds], atol=1e-5, rtol=0)
        or not isclose(fsum(dt), seconds, rel_tol=1e-12)
    ):
        raise ValueError("Incomplete mission partition.")
    return left + dt / 2, dt, len(widths)


def sample(folder: Path, name: str, factor: int):
    started = monotonic()
    cfg, epoch, seconds = _setup(name)
    root = folder / "blocks"
    root.mkdir(exist_ok=True, parents=True)
    verify_installation()
    acc = (model._MissionIntegral(*SPECIES["proton"]), model._MissionIntegral(*SPECIES["electron"]))
    mid, dt, per_turn = grid(cfg.orbit, seconds, factor)
    hits = 0

    def reduce(job):
        times, weights = job
        p = model._positions_at_seconds(cfg.orbit, epoch, times)
        item = block_entry(root, SCHEMA, acc, p, weights)
        parts = read_blocks(item, acc, len(p), weights is None)
        hit = parts is not None
        if parts is None:
            protons, electrons = run_irene(p, model.AP9_KNOTS_MEV, model.AE9_KNOTS_MEV)
            parts = (
                Block.reduce(acc[0], protons, len(p), weights),
                Block.reduce(acc[1], electrons, len(p), weights),
            )
            write_blocks(item, parts)
        return (p[:, 0] - epoch) * 86400, parts, hit

    def observe(times, weights):
        nonlocal hits
        # Balance each wave across at most three independent AP9/AE9 pairs.
        count = 3 * ceil(len(times) / 36000)
        cuts = np.linspace(0, len(times), count + 1, dtype=int)
        chunks = [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if a < b]
        jobs = ((times[s], None if weights is None else weights[s]) for s in chunks)
        done = 0
        for utc, parts, hit in ordered_pairs(reduce, jobs, 6):
            for a, part in zip(acc, parts, strict=True):
                part.apply(a, utc)
            hits += int(hit)
            done += len(utc)
            print(
                name,
                factor,
                "probes" if weights is None else "cells",
                f"{done}/{len(times)}",
                round(monotonic() - started, 2),
                "s",
                flush=True,
            )

    print(name, factor, "start", len(mid), per_turn, flush=True)
    observe(mid, dt)
    probes = model._mission_peak_times(seconds, [a.brackets for a in acc], OFFSET)
    observe(probes, None)
    if any(a.rows != len(mid) for a in acc):
        raise ValueError("Unexpected number of weighted samples.")
    return dict(
        schema=SCHEMA,
        model=model.IreneMissionErbModel.version,
        name=name,
        orbit=asdict(cfg.orbit),
        epoch=epoch,
        seconds=seconds,
        factor=factor,
        per_turn=per_turn,
        rows=len(mid),
        max_dt=float(dt.max()),
        probes=len(probes),
        offset=OFFSET,
        cached_blocks=hits,
        elapsed=monotonic() - started,
        spectra={
            key: dict(
                x=a.grid.tolist(), maximum_flux=a.peak.tolist(), mission_fluence=a.fluence.tolist()
            )
            for key, a in zip(("proton", "electron"), acc, strict=True)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--orbit", nargs="+", required=True, choices=["GEO", "HEO", "LEO"])
    parser.add_argument("--factor", nargs="+", type=int, required=True, choices=[2, 4, 8, 16])
    args = parser.parse_args()
    for name in args.orbit:
        for factor in args.factor:
            path = args.folder / f"{name}_{factor}.json"
            if path.exists():
                raise FileExistsError(path)
            report = sample(args.folder, name, factor)
            write_new_json_report(path, dict(report, sha256=_signature(report)))
            print(path, "saved", report["cached_blocks"], "cache hits", flush=True)


if __name__ == "__main__":
    main()
