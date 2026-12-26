"""Recheck the five-year peak envelope at UTC boundaries, without new time weights."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np

from radar.erb import irene as model
from radar.erb.irene_cli import run_irene
from radar.erb.irene_io import IreneSamples
from radar.report_io import write_new_json_report
from scripts import check_irene_full as full
from scripts.audit_irene_full import BLOCKS, _grid, _match
from scripts.check_irene_full import Record
from scripts.check_irene_mean_al import _sources, transport


def refine(name: str, original: Record, times: np.ndarray,
           samples: tuple[IreneSamples, IreneSamples]) -> Record:
    """Interpolate simultaneous rows, then take the maximum; never average probes."""
    _, _, seconds = full._setup(name)
    if not np.array_equal(times, model._utc_peak_times(seconds, 1 / original["scale"])):
        raise ValueError("Unexpected UTC probe grid.")
    sources = _sources(name, original["spectra"])
    result = deepcopy(original)
    result["model"] = model.IreneMissionErbModel.version
    result["utc_peaks"] = {}
    for (sp, grids), data in zip(full.SPECIES.items(), samples, strict=True):
        label = f"{sp} maximum_flux"
        source = sources[label]
        acc = model._MissionIntegral(*grids)
        acc.peak[:] = source.y
        indices = acc.probe(data, times)
        changed = acc.peak > source.y
        peak = replace(source, y=tuple(acc.peak.tolist()))
        result["spectra"][label].update(y=list(peak.y), integral=peak.integral_conserved())
        result["utc_peaks"][sp] = dict(
            offset_s=1 / original["scale"], rows=len(times),
            changed_channels=int(changed.sum()),
            peak_times_s=np.unique(times[indices[changed]]).tolist(),
            flux_sha256=data.flux_sha256, adiabat_sha256=data.adiabat_sha256,
            diagnostics=data.diagnostics(),
        )
    result["layers"] = transport(name, result["spectra"])
    for depth, layer in original["layers"].items():
        for sp in full.SPECIES:
            label = f"{sp} mission_fluence"
            if layer[label] != result["layers"][depth][label]:
                raise ValueError("Unexpected fluence change after transport.")
    return result


def check(folder: Path, name: str) -> Record:
    """Rebuild the midpoint evidence before running only the additional instants."""
    cfg, epoch, duration = full._setup(name)
    baselines = []
    for scale in (1, 2):
        baseline = _grid(folder, name, scale, {})
        if baseline is None:
            raise ValueError(f"Incomplete midpoint archive for {name}-{scale}.")
        baselines.append(baseline)
    before = full.check_grids(*baselines)
    _match(folder / f"{name}-check.json", before)
    runs = []
    for original in baselines:
        times = model._utc_peak_times(duration, 1 / original["scale"])
        positions = model._positions_at_seconds(cfg.orbit, epoch, times)
        pair = run_irene(positions, model.AP9_KNOTS_MEV, model.AE9_KNOTS_MEV, workers=2)
        runs.append(refine(name, original, times, pair))
    return dict(
        status="INCOMPLETE", normative_export_allowed=False,
        method="utc_day_brackets_no_fluence_weight", epoch_mjd=epoch,
        baseline_sha256=[full._signature(r) for r in baselines],
        before=before, after=full.check_grids(*runs), runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--orbit", choices=BLOCKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.folder.resolve()):
        parser.error("Choose a new file outside the midpoint archive.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tempfile.tempdir = str(args.output.resolve().parent)
    report = check(args.folder, args.orbit)
    write_new_json_report(args.output, report)
    for key in ("before", "after"):
        print(key, {k: v for k, v in report[key].items() if k != "layers"})
