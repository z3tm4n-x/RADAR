"""Replay a saved IRENE proton spectrum without rerunning the environment model.

Read only the declared incident samples and the historical exit cells. Recompute
the current primary + GL4 response and independently measure the area past the
physical incident endpoint. No release decision or overwrite of the project.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from math import fsum, isclose
from pathlib import Path

import numpy as np

from radar.core.project_snapshot import calculation_config_from_snapshot
from radar.core.types import AssessmentMode
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene import AP9_MEV, AP9_KNOTS_MEV
from radar.erb.irene_shielding import incident_spectrum
from radar.erb.shielding import calculate_erb_proton_shielding_spectrum
from radar.shielding.mission_local import LocalMissionGL4
from radar.shielding.resources import load_normative_shielding_tables


def area(edges: tuple[float, ...], y: tuple[float, ...], threshold: float) -> float:
    return fsum(
        v * max(0.0, b - max(a, threshold))
        for a, b, v in zip(edges[:-1], edges[1:], y, strict=True)
    )


def check(project: Path, saved: Path) -> None:
    inputs = json.loads(project.read_text(encoding="utf-8"))["calculation_config"]
    config = calculation_config_from_snapshot(inputs)
    peak = config.assessment_mode is AssessmentMode.PEAK
    data = json.loads(saved.read_text(encoding="utf-8"))
    if data["calculation_config"] != inputs:
        raise ValueError("Input and saved run differ.")
    tables = {t["table_id"]: t for t in data["calculation_result"]["output_tables"]}
    kind = "maximum_flux" if peak else "mission_fluence"
    q = "maximum_differential_flux" if peak else "differential_fluence"
    rows = tables[f"erb_proton_{kind}_{q}_on_orbit"]["rows"]
    if tuple(r["x"] for r in rows) != AP9_MEV:
        raise ValueError("Expected the complete AP9 grid.")
    source = incident_spectrum(
        "AP9",
        np.zeros(len(AP9_KNOTS_MEV)),
        peak=peak,
        seconds=config.mission.lifetime_years * ERB_SECONDS_PER_YEAR,
    )
    source = replace(source, y=tuple(r["value"] for r in rows))
    backend = LocalMissionGL4.for_config(config)
    physics = replace(load_normative_shielding_tables(include_hze=False), mission_gl4=backend)
    for d in config.shielding.thicknesses_g_cm2:
        label = f"{d:g}".replace(".", "_")
        previous = tables[f"erb_t{label}_{kind}_erb_proton_total_energy_behind_al"]
        old_edges = tuple(
            json.loads(next(m["value"] for m in previous["metadata"] if m["key"] == "bin_edges"))
        )
        old = tuple(r["value"] for r in previous["rows"])
        transported = calculate_erb_proton_shielding_spectrum(
            spectrum=source, tables=physics, thickness_g_cm2=d
        )
        total = transported.total
        edges = total.bin_edges
        if edges is None or edges[-1] > AP9_MEV[-1]:
            raise ValueError("Invalid AP9 endpoint.")
        expected, actual = area(old_edges, old, 0), area(edges, total.y, 0)
        if not isclose(expected, actual, rel_tol=1e-10):
            raise ValueError("AP9 area changed.")
        # A step at a histogram edge is exact. A step *inside* the same
        # cell is not: compare with the incident linear function to show why
        # a response calculation must insert its own threshold first.
        table = physics.proton_al_range

        def direct(t: float) -> float:
            path = np.interp(t, table.energy_mev, table.range_g_cm2) + d
            lower = float(np.interp(path, table.range_g_cm2, table.energy_mev))
            if lower >= source.x[-1]:
                return 0.0
            if lower < source.x[-2]:
                raise ValueError("Threshold is not on the final linear source segment.")
            low = float(np.interp(lower, source.x, source.y))
            return (source.x[-1] - lower) * (low + source.y[-1]) / 2

        edge = old_edges[-2]
        if not isclose(area(edges, total.y, edge), direct(edge), rel_tol=1e-10):
            raise ValueError("AP9 upper-band count differs from the direct threshold integral.")
        print(
            json.dumps(
                dict(
                    mode=kind,
                    depth=d,
                    old_over_2000=area(old_edges, old, 2000),
                    new_over_2000=area(edges, total.y, 2000),
                    old=expected,
                    new=actual,
                    old_bin_above_1900=area(old_edges, old, 1900),
                    new_bin_above_1900=area(edges, total.y, 1900),
                    direct_above_1900=direct(1900),
                    last_edges=edges[-3:],
                    tail=total.y[-2:],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("saved", type=Path)
    args = parser.parse_args()
    check(args.project, args.saved)
