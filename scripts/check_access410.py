"""Independent orbital reduction of the two EQ1600 proton sources (no Al).

Reuse external spectra, not the production trajectory, access or time reducer.
The cutoff bound is specific to the circular equatorial case and Kp=3.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from radar.core.types import Particle, SpectrumQuantity
from radar.pipelines.execution import JointSources, build_pipeline_source_models
from scripts.check_zh_m2 import MONTH, R, reference_table, threshold, trajectory
from scripts.run_comparison410 import SCENARIOS, validate


def lower_bound(hours):
    # At zero latitude the tabulated cutoff between longitudes is linear.
    # Both branches of Zh.6 are increasing in Rc at fixed hour (a>0, b<0).
    quiet = reference_table()((0., np.arange(0., 360., 30.))).min()
    rc = quiet * ((R + 450.) / (R + 1600.)) ** 2
    minimum = threshold(rc, np.arange(hours) * (24. / hours), 3).min()
    return float(np.hypot(1000 * minimum, 938.) - 938.)


def check(folder):
    case = SCENARIOS["EQ1600"]
    data = json.loads((folder / "radar_EQ1600.json").read_bytes())
    cfg = case.config("peak")
    if data["scenario"] != asdict(case) or cfg.kp != 3:
        raise ValueError("Unexpected EQ1600 input")
    sources = JointSources(cfg, build_pipeline_source_models(cfg))
    saved = {}
    for mode in ("fluence", "peak"):
        tables = [t for t in data["series"] if t["mode"] == mode]
        validate(tables, "peak" if mode == "peak" else "cumulative")
        for t in tables:
            if t["kind"] == "proton" and t["depth"] is None and t["source"] in ("gcr", "sep"):
                saved[t["source"], mode] = t

    bound = lower_bound(24)
    print("Minimum energy, MeV (24 / 2400 MLT nodes):", bound, lower_bound(2400))
    energies = np.unique(np.concatenate([t["x"] for t in saved.values()]))
    rigidity = np.sqrt(energies * (energies + 1876.)) / 1000.
    monthly = trajectory(cfg.orbit, rigidity, 120, 24, months=12)["uniform"]
    modes = {SpectrumQuantity.DIFFERENTIAL_FLUENCE: "fluence",
             SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX: "peak",
             SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX: "peak"}
    for src, products in (("sep", sources.sep.products), ("gcr", sources.gcr.products)):
        for p in products:
            s = p.spectrum
            if s.particle != Particle.PROTON or s.quantity not in modes:
                continue
            mode = modes[s.quantity]
            table = saved.pop((src, mode))
            if tuple(table["x"]) != s.x:
                raise ValueError("Source and export grids differ")
            access = monthly[:, np.searchsorted(energies, s.x)]
            if src == "sep":
                expected = s.y * access.mean(axis=0)
            else:
                if len(p.bins) != 12 or any(row.akl for row in p.bins):
                    raise ValueError("Unexpected proton history")
                rates = np.array([row.main_and_nek for row in p.bins]) * access
                expected = rates.max(axis=0) if mode == "peak" else rates.sum(axis=0) * MONTH
            y = np.asarray(table["y"])
            closed = np.asarray(s.x) <= bound
            if (not np.array_equal(closed, y == 0) or not np.array_equal(closed, expected == 0)
                    or not np.allclose(y, expected, rtol=1e-10, atol=0.)):
                raise ValueError(f"{src} {mode}: unexpected cutoff or orbital flux")
            print(src, mode, len(y), "zeros", closed.sum(),
                  "max relative", np.max(np.abs(y[~closed] / expected[~closed] - 1)))
    if saved:
        raise ValueError(f"Unchecked spectra: {list(saved)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
