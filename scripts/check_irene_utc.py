"""Recheck five-year peaks at UTC boundaries and optionally around channel maxima."""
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
from scripts.irene_peak_rows import collect, locations


def refine(name: str, original: Record, times: np.ndarray,
           samples: tuple[IreneSamples, IreneSamples],
           brackets: list[model._PeakBrackets] | None = None) -> Record:
    """Interpolate simultaneous rows, then take the maximum; never average probes."""
    _, _, seconds = full._setup(name)
    offset = 1 / original["scale"]
    if not np.array_equal(times, model._mission_peak_times(seconds, brackets or [], offset)):
        raise ValueError("Unexpected peak probe grid.")
    sources = _sources(name, original["spectra"])
    result = deepcopy(original)
    operator = model.IreneMissionErbModel
    result["model"] = operator.utc_version if brackets is None else operator.version
    key = "utc_peaks" if brackets is None else "mission_peaks"
    result[key] = {}
    for (sp, grids), data in zip(full.SPECIES.items(), samples, strict=True):
        label = f"{sp} maximum_flux"
        source = sources[label]
        acc = model._MissionIntegral(*grids)
        acc.peak[:] = source.y
        indices = acc.probe(data, times)
        changed = acc.peak > source.y
        peak = replace(source, y=tuple(acc.peak.tolist()))
        result["spectra"][label].update(y=list(peak.y), integral=peak.integral_conserved())
        result[key][sp] = dict(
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


def check(folder: Path, name: str, cache: Path | None = None, workers: int = 2) -> Record:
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
    if cache is not None:
        if cache.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Keep the row cache outside the midpoint archive.")
        collect(folder, cache, [name], workers)
    runs = []
    for original in baselines:
        scale = original["scale"]
        brackets = None if cache is None else locations(folder, cache, name, scale)
        times = model._mission_peak_times(duration, brackets or [], 1 / scale)
        positions = model._positions_at_seconds(cfg.orbit, epoch, times)
        pair = run_irene(positions, model.AP9_KNOTS_MEV, model.AE9_KNOTS_MEV, workers=2)
        runs.append(refine(name, original, times, pair, brackets))
    return dict(
        status="INCOMPLETE", normative_export_allowed=False,
        method=("utc_day_brackets_no_fluence_weight" if cache is None else
                "utc_and_channel_brackets_no_fluence_weight"), epoch_mjd=epoch,
        baseline_sha256=[full._signature(r) for r in baselines],
        before=before, after=full.check_grids(*runs), runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--orbit", choices=BLOCKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--peak-rows", type=Path, help="Cache for v3; omit for UTC-only v2.")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.folder.resolve()):
        parser.error("Choose a new file outside the midpoint archive.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tempfile.tempdir = str(args.output.resolve().parent)
    report = check(args.folder, args.orbit, args.peak_rows, args.workers)
    write_new_json_report(args.output, report)
    for key in ("before", "after"):
        print(key, {k: v for k, v in report[key].items() if k != "layers"})
