"""Isolated polar sampling trial. Never register its results in the 4.10 queue."""

import argparse
from dataclasses import replace
from math import floor
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

from radar.erb import ErbModelInput, IreneMissionErbModel, irene_fast
from radar.erb.irene import _period
from radar.erb.irene_mission import cell_widths
from radar.erb.workers import erb_workers
from radar.local_cache import local_cache
from radar.report_io import write_new_json_report
from radar.shielding.mission_local import LocalMissionGL4
from radar.shielding.resources import load_normative_shielding_tables
from scripts.check_irene_grid import compare_products, fast_acceptable
from scripts.run_stage410 import digest, load, pins, receipt
from scripts.stage410_checks import require
from scripts.stage410_plan import Case, plan

POLAR = ("PO450", "SS600", "SS800", "PO1500")
COUNT = 512
GROUP = 6
METHOD = "trial_polar_512_time_longitude_6_cells"


def polar_sample(orbit, seconds, *, group):
    """Use one longitude-balanced design. Tail and short groups keep their own widths."""
    require(group == 1, "The trial does its own grouping")
    require(
        orbit.perigee_altitude_km == orbit.apogee_altitude_km < 2000
        and 60 <= orbit.inclination_deg <= 120,
        "Expected a low circular polar test orbit",
    )
    period = _period(orbit)
    complete = floor(seconds / period)
    require(complete >= COUNT, "Not enough full turns")
    ids = irene_fast.select(orbit, np.arange(complete), COUNT, True)
    widths = cell_widths(orbit)
    require(np.all(widths == 1), "Unexpected parent grid")
    starts = np.arange(0, len(widths), GROUP) * (period / len(widths))
    dt = np.diff(np.r_[starts, period])
    require(np.max(dt) <= 30 + 1e-9, "Unexpected time step")
    mid = ids[:, None] * period + (starts + dt / 2)
    remainder = seconds - complete * period
    tail = starts[starts < remainder]
    last = np.diff(np.r_[tail, remainder])
    times = np.r_[mid.ravel(), complete * period + (tail + last / 2)]
    weights = np.r_[np.tile(dt * (complete / COUNT), COUNT), last]
    require(
        len(times) == len(weights)
        and 0 < times[0] < times[-1] < seconds
        and np.all(np.diff(times) > 0)
        and np.all(weights > 0)
        and np.isclose(weights.sum(), seconds, rtol=1e-12, atol=1e-6),
        "Invalid polar quadrature",
    )
    return irene_fast.TurnSample(ids, times, weights, METHOD)


def reference_rows(root, fingerprint, name, dense):
    if dense:
        return receipt(root, name + "_dense", fingerprint)["dense"]
    rows = {}
    for mode, kind in (("peak", "maximum_flux"), ("cumulative", "mission_fluence")):
        report = receipt(root, f"{name}_9_{mode}", fingerprint)
        for species in ("proton", "electron"):
            rows[f"{species} {kind}"] = report["belts"][species]
    return rows


def compare(candidate, rows, tables):
    require(candidate.keys() == rows.keys() and len(rows) == 4, "Missing spectra")
    reference = {}
    for key, spectrum in candidate.items():
        row = rows[key]
        require(
            tuple(row["x"]) == spectrum.x
            and row["unit"] == spectrum.y_unit.value
            and row.get("edges") is None
            and spectrum.bin_edges is None
            and len(row["y"]) == len(spectrum.x),
            f"Incompatible reference: {key}",
        )
        reference[key] = replace(spectrum, y=tuple(row["y"]))
    report = compare_products(candidate, reference, tables)
    require(len(report["comparisons"]) == 44, "Incomplete comparison")
    return dict(within_10_percent=fast_acceptable(report["comparisons"]), **report)


def trial(cfg):
    # Only replace the quadrature factory in this standalone interpreter.
    # Group=1 disables the normal fast grouping; the test factory takes six cells.
    with patch.object(irene_fast, "representative_turns", polar_sample):
        run = IreneMissionErbModel().calculate(ErbModelInput(cfg))
    meta = dict(run.method_metadata)
    require(
        meta["irene_turn_selection"] == METHOD
        and int(meta["irene_selected_turns"]) == COUNT
        and meta["irene_fast_verified_for_project"] == "false",
        "Unexpected sampling design",
    )
    products = {
        f"{p.spectrum.particle.value} {p.kind.value}": p.spectrum
        for p in run.products
        if p.kind.value in ("maximum_flux", "mission_fluence")
    }
    return products, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=(2, 4, 6), default=2)
    parser.add_argument("--orbit", choices=POLAR, nargs="+", default=POLAR)
    parser.add_argument("--dense", action="store_true", help="Require completed all-turn controls")
    args = parser.parse_args()
    root = args.series.resolve()
    out = args.output.resolve()
    require(not out.is_relative_to(root), "Keep trials outside the frozen series")
    manifest = root / "manifest.json"
    frozen = load(manifest)
    fingerprint = digest(manifest)
    script = Path(__file__)
    version = digest(script)
    require(frozen["order"] == plan()["order"], "Unexpected series")
    kind = "dense" if args.dense else "fast"
    for name in args.orbit:
        target = out / f"{name}_{kind}.json"
        require(not target.exists(), f"Already evaluated: {target}; select remaining --orbit")
        require(frozen["pins"] == pins(), "Source or data drift")
        rows = reference_rows(root, fingerprint, name, args.dense)
        cfg = replace(Case(name, "9", "peak").expected(), irene_fast_group=1)
        cache = out / "cache" / name
        fresh = not cache.exists()
        print(name, kind, "starting", flush=True)
        with local_cache(cache), erb_workers(args.workers):
            start = monotonic()
            products, meta = trial(cfg)
            elapsed = monotonic() - start
            tables = replace(
                load_normative_shielding_tables(include_hze=False),
                mission_gl4=LocalMissionGL4.for_config(cfg),
            )
            stats = compare(products, rows, tables)
        require(
            fingerprint == digest(manifest)
            and version == digest(script)
            and frozen["pins"] == pins(),
            "Version changed during trial",
        )
        write_new_json_report(
            target,
            dict(
                orbit=name,
                manifest=fingerprint,
                script=version,
                reference=kind,
                workers=args.workers,
                fresh_cache=fresh,
                irene_seconds=elapsed,
                parent_cells=GROUP,
                metadata=meta,
                candidate={k: dict(x=s.x, y=s.y, unit=s.y_unit.value) for k, s in products.items()},
                **stats,
            ),
        )
        print(name, round(elapsed, 2), stats["within_10_percent"], stats["by_mode"], flush=True)


if __name__ == "__main__":
    main()
