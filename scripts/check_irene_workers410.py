"""Uncached 4/6 worker crossover on identical polar IRENE Mean inputs."""

import argparse
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from statistics import median
from time import monotonic

from radar.erb import irene as model
from radar.erb.irene_cache import Block
from radar.erb.irene_cli import run_irene
from radar.erb.irene_mission import bisect_mission_block, mission_blocks
from radar.erb.workers import ordered_pairs
from radar.report_io import write_new_json_report
from scripts.check_irene_full import SPECIES, _signature
from scripts.stage410_checks import require
from scripts.stage410_plan import Case


def evaluate(block):
    samples = run_irene(block.positions, model.AP9_KNOTS_MEV, model.AE9_KNOTS_MEV, workers=2)
    return [
        asdict(
            Block.reduce(model._MissionIntegral(*grids), sample, len(block.seconds), block.seconds)
        )
        for grids, sample in zip(SPECIES.values(), samples, strict=True)
    ]


def benchmark(blocks):
    runs = []
    baseline = None
    for workers in (4, 6, 6, 4):
        start = monotonic()
        result = list(ordered_pairs(evaluate, iter(blocks), workers))
        elapsed = monotonic() - start
        # Includes both file hashes, diagnostics, maxima, argmax and weighted sums.
        signature = _signature(result)
        require(baseline in (None, signature), "Unequal outputs across schedules")
        baseline = signature
        runs.append(dict(workers=workers, seconds=elapsed, signature=signature))
        print(workers, round(elapsed, 2), signature, flush=True)
    times = [median(r["seconds"] for r in runs if r["workers"] == w) for w in (4, 6)]
    return dict(runs=runs, speedup=times[0] / times[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh benchmark output path")
    orbit = Case("PO450", "9", "peak").expected().orbit
    epoch = 61041  # 2026-01-01 UTC
    base = mission_blocks(orbit, epoch, 86400, block_rows=1200)
    blocks = [bisect_mission_block(orbit, epoch, b) for b in islice(base, 6)]
    require(len(blocks) == 6, "Expected six blocks")
    write_new_json_report(
        args.output,
        dict(
            orbit=asdict(orbit),
            epoch=epoch,
            model=model.IreneMissionErbModel.version,
            rows=[len(b.seconds) for b in blocks],
            **benchmark(blocks),
        ),
    )


if __name__ == "__main__":
    main()
