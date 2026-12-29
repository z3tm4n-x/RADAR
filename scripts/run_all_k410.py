"""On-orbit products for every spectral column in Appendix K, before Al."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from radar.core.project import CalculationConfig, MethodologyConfig, OrbitConfig
from radar.core.types import OrbitType, RadiationProductKind
from radar.erb.model import ErbModelInput
from radar.erb.workers import erb_workers
from radar.local_cache import local_cache
from radar.pipelines.sep_source_products import apply_ost_geomagnetic_penetration_to_sep_products
from radar.report_io import write_new_json_report
from radar.sep.model import SepModelInput
from radar.shielding.mission_grids import mission_source_models
from radar.version import __version__
from scripts.run_k_ae8 import MISSION, PROFILE


def columns(sep):
    # §6.4 and the headings in K (including the special 700 km column).
    common = [400, 600, 800, 1000, 1500 if sep else 1700, 2000, 2500, 3000,
              4000, 5000, 6000, 8000, 10000, 15000, 20000, 30000]
    for tab, angle in enumerate((51.6, 98) if sep else (30, 60), 1):
        orbits = [OrbitConfig.circular(h, angle) for h in common]
        if tab == (2 if sep else 1):
            orbits.insert(2, OrbitConfig.circular(700, 98))
        if tab == 1:
            orbits.append(OrbitConfig.circular(36000, 0))
        for col, orbit in enumerate(orbits):
            yield tab, col, orbit
    for tab, cases in enumerate([[(320, 20000), (520, 250000)], [(600, 40000), (1500, 40000)]], 3):
        for i, (perigee, apogee) in enumerate(cases):
            for j, angle in enumerate((0, 45, 90)):
                yield tab, i * 3 + j, OrbitConfig(OrbitType.ELLIPTIC, perigee, apogee, 63, angle)


def spectra(sep, *, fluence_only=False):
    base = CalculationConfig(
        mission=MISSION, orbit=OrbitConfig.circular(400, 60), kp=3,
        methodology=MethodologyConfig(profile=PROFILE), mission_grid_v3=True,
    )
    if sep:
        model, _, _ = mission_source_models(base)
        (external,) = (
            p for p in model.calculate(SepModelInput(MISSION)).products
            if p.kind is RadiationProductKind.MISSION_FLUENCE and p.spectrum.particle.value == "proton"
        )
    for tab, col, orbit in columns(sep):
        cfg = replace(base, orbit=orbit)
        source = "sep" if sep else "erb"
        print(source, tab, col, flush=True)
        if sep:
            result = apply_ost_geomagnetic_penetration_to_sep_products(config=cfg, products=(external,))
        else:
            _, _, belt = mission_source_models(cfg)
            if fluence_only:
                # The optional peak probes are separate from the mean/fluence.
                belt = replace(belt, peak_rounds=0)
            result = belt.calculate(ErbModelInput(cfg, belt.solar_activity))
        rows = [p.spectrum for p in result.products if p.kind is RadiationProductKind.MISSION_FLUENCE]
        if {s.particle.value for s in rows} != ({"proton"} if sep else {"electron", "proton"}):
            raise ValueError(f"Missing fluence at {orbit}")
        for s in rows:
            group = 3 if sep else 1 if s.particle.value == "electron" else 2
            key = f"К.{group}.{tab}"
            params = dict(s.transformation_chain[-1].parameters)
            gaps = params.get("radbelt_unavailable_bins_zero_based", "")
            yield dict(run=f"{key}:{col}", id=key, column=col, source=source,
                       kind=s.particle.value, mode="fluence", depth=None, orbit=asdict(orbit),
                       x=s.x, y=s.y, edges=s.bin_edges, status=s.completeness.value,
                       unavailable=[int(i) for i in gaps.split(",") if i])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", choices=("sep", "erb"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--cache-dir", type=Path)
    cli.add_argument("--fluence-only", action="store_true")
    opt = cli.parse_args()
    with erb_workers(opt.workers), local_cache(opt.cache_dir):
        rows = list(spectra(opt.source == "sep", fluence_only=opt.fluence_only))
        write_new_json_report(opt.output, dict(version=__version__, mission=asdict(MISSION),
                                              profile=PROFILE.value, kp=3,
                                              fluence_only=opt.fluence_only, series=rows))
