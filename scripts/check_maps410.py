"""Recheck both AE8/AP8 grids without resuming or modifying the pinned 4.10 queue."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from radar.erb import ErbModelInput
from radar.erb.workers import ae8_workers
from radar.local_cache import CacheEntry, local_cache
from radar.report_io import write_new_json_report
from radar.shielding.mission_grids import mission_source_models
from radar.shielding.mission_local import LocalMissionGL4
from radar.shielding.resources import load_normative_shielding_tables
from radar.solar_activity.model import build_calculation_solar_activity
from scripts.check_irene_grid import compare_products
from scripts.run_stage410 import digest, pins
from scripts.stage410_checks import require
from scripts.stage410_plan import ORBITS, Case


def check(name):
    cfg = Case(name, "8", "peak").expected()
    base = mission_source_models(cfg)[2]
    inputs = ErbModelInput(cfg, build_calculation_solar_activity(cfg))
    tables = replace(
        load_normative_shielding_tables(include_hze=False),
        mission_gl4=LocalMissionGL4.for_config(cfg),
    )
    stages, records = [], []
    for scale in (1, 2):
        model = replace(
            base,
            anomaly_samples=scale * base.anomaly_samples,
            node_samples=scale * base.node_samples,
        )
        run = model.calculate(inputs)
        spectra = {
            f"{p.spectrum.particle.value} {p.kind.value}": p.spectrum
            for p in run.products
            if p.kind.value in ("maximum_flux", "mission_fluence")
        }
        stages.append(spectra)
        records.append(
            dict(
                scale=scale,
                metadata=dict(run.method_metadata),
                spectra={
                    k: dict(
                        x=s.x,
                        edges=s.bin_edges,
                        y=s.y,
                        unit=s.y_unit.value,
                        support=dict(s.transformation_chain[-1].parameters),
                    )
                    for k, s in spectra.items()
                },
            )
        )
    stats = compare_products(*stages, tables)
    require(len(stats["comparisons"]) == 44, "Incomplete RADBELT comparison")
    return dict(orbit=name, version=base.version, grids=records, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--read-cache", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    original = CacheEntry.load

    def load(entry, limit):
        data = original(entry, limit)
        if data is not None or args.read_cache is None:
            return data
        # Same key and digest checks, no writes into an earlier run.
        return original(replace(entry, path=args.read_cache / entry.path.name), limit)

    if args.read_cache:
        require(
            args.read_cache.is_dir()
            and not args.output.resolve().is_relative_to(args.read_cache.resolve()),
            "Invalid read cache",
        )
    args.output.mkdir(parents=True, exist_ok=False)
    initial = pins()
    write_new_json_report(
        args.output / "manifest.json",
        dict(pins=initial, driver=digest(Path(__file__)), orbits=ORBITS, workers=args.workers),
    )
    with (
        local_cache(args.output / "cache"),
        ae8_workers(args.workers),
        patch.object(CacheEntry, "load", load),
    ):
        # Exercise the narrowest known crossings before the rest of the matrix.
        for name in dict.fromkeys(("GT28", "HE270", "EL12", *ORBITS)):
            start = perf_counter()
            result = check(name)
            require(initial == pins(), "Calculation inputs changed")
            write_new_json_report(args.output / f"{name}.json", result)
            print(name, round(perf_counter() - start, 1), result["all_products"], flush=True)


if __name__ == "__main__":
    main()
