"""Read-only replay of 4.10 Mean reductions, not of individual IRENE flux rows.

Regenerate the production coordinates and weights to locate the exact cached
blocks. The production accumulators only identify where to query extra peaks.
Check the published numbers by a separate max and correctly rounded summation.
"""

from datetime import date
from math import ceil, fsum
from pathlib import Path

import numpy as np

from radar.erb import irene as model
from radar.erb.irene_cache import block_entry, read_blocks
from radar.erb.irene_fast import clip_brackets, paired_midpoints, representative_turns
from radar.erb.irene_mission import bisect_mission_block, mission_blocks
from scripts.stage410_plan import Case

BLOCK_ROWS = 10000


def _check_species(grid, parts, expected, species):
    midpoints = [b for b in parts if b.fluence is not None]
    base = np.max([b.peak for b in midpoints], axis=0)
    peak = np.max([b.peak for b in parts], axis=0)
    fluence = np.array([fsum(v) for v in zip(*(b.fluence for b in midpoints), strict=True)])
    for kind, unit, values in (
        ("maximum_flux", "cm^-2 s^-1 MeV^-1", peak),
        ("mission_fluence", "cm^-2 MeV^-1", fluence),
    ):
        label = f"{species} {kind}"
        row = expected[label]
        y = np.asarray(row["y"])
        if (
            row["unit"] != unit
            or not np.array_equal(grid, row["x"])
            or not np.array_equal(values == 0, y == 0)
            or not np.isfinite(y).all()
        ):
            raise ValueError(f"{label}: different unit, grid, zero mask or invalid ordinate")
        if kind == "maximum_flux" and not np.array_equal(peak, y):
            raise ValueError(f"{label}: peak differs from the block maximum")
        if kind == "mission_fluence":
            valid = y > 0
            error = float(np.max(np.abs(fluence[valid] / y[valid] - 1), initial=0))
            if np.any(y < 0) or error > 1e-12:
                raise ValueError(f"{label}: fluence differs from the block sum")
    return int(np.count_nonzero(peak > base)), error


def replay(cache: Path, name: str, dense: bool, expected: dict) -> dict:
    """Check both species and modes. A miss never runs IRENE or writes a cache."""
    cfg = Case(name, "9", "peak").expected()
    orbit = cfg.orbit
    seconds = cfg.mission.lifetime_years * 31557600
    epoch = (date(cfg.mission.launch_year, 1, 1) - date(1858, 11, 17)).days
    pair = (
        model._MissionIntegral(model.AP9_KNOTS_MEV, model.AP9_MEV),
        model._MissionIntegral(model.AE9_KNOTS_MEV, model.AE9_MEV),
    )
    blocks, durations = [], []

    def lookup(positions, weights):
        key = block_entry(cache, model.IreneMissionErbModel.version, pair, positions, weights)
        parts = read_blocks(key, pair, len(positions), weights is None)
        if parts is None:
            raise FileNotFoundError(f"{name}: missing or invalid IRENE block: {key.path}")
        blocks.append(parts)
        return parts

    def midpoint(positions, weights, times):
        durations.append(float(weights.sum()))
        for acc, part in zip(pair, lookup(positions, weights), strict=True):
            part.apply(acc, times)

    brackets = [a.brackets for a in pair]
    if dense:
        for parent in mission_blocks(orbit, epoch, seconds, block_rows=BLOCK_ROWS):
            b = bisect_mission_block(orbit, epoch, parent)
            midpoint(b.positions, b.seconds, (b.positions[:, 0] - epoch) * 86400)
    else:
        sample = representative_turns(orbit, seconds, group=cfg.irene_fast_group)
        if sample.membership is not None:
            brackets = paired_midpoints(
                sample, orbit, epoch, BLOCK_ROWS, lookup, pair, 1, durations
            )
        else:
            n = len(sample.times)
            count = min(n, 3 * ceil(n / (3 * BLOCK_ROWS)))
            for idx in np.array_split(np.arange(n), count):
                t = sample.times[idx]
                midpoint(model._positions_at_seconds(orbit, epoch, t), sample.weights[idx], t)
        for bracket in brackets:
            clip_brackets(bracket, model._period(orbit), seconds)
    elapsed = fsum(durations)
    if abs(elapsed - seconds) > 1e-5:
        raise ValueError(f"{name}: wrong mission weight")

    times = model._mission_peak_times(seconds, brackets, 0.5)
    positions = model._positions_at_seconds(orbit, epoch, times)
    probe_blocks = 1 if dense else min(3, len(positions))
    for chunk in np.array_split(positions, probe_blocks):
        lookup(chunk, None)

    results = [
        _check_species(pair[j].grid, [b[j] for b in blocks], expected, species)
        for j, species in enumerate(("proton", "electron"))
    ]
    return dict(
        blocks=len(blocks),
        probe_blocks=probe_blocks,
        seconds=elapsed,
        peak_nodes=sum(len(a.grid) for a in pair),
        probe_improved_nodes=sum(n for n, _ in results),
        max_fluence_relative=max(err for _, err in results),
    )
