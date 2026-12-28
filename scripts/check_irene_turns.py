"""Diagnostic only: estimate Mean from representative revolutions of a five-year run."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from math import floor, isclose
from pathlib import Path
from time import monotonic

import numpy as np

from radar.core.project import fast_irene_group
from radar.erb import ErbModelInput
from radar.erb import irene as model
from radar.erb.irene_cli import run_irene
from radar.erb.irene_io import read_irene_samples
from radar.erb.irene_mission import cell_widths, turn_design
from radar.erb.irene_fast import select
from radar.erb.workers import erb_workers
from radar.local_cache import local_cache
from radar.report_io import write_new_json_report
from radar.shielding.mission_local import LocalMissionGL4
from radar.shielding.resources import load_normative_shielding_tables
from scripts.check_irene_full import SPECIES, _setup, _signature
from scripts.check_irene_grid import compare_spectra, fast_acceptable
from scripts.check_irene_mean_al import _sources
from scripts.sample_irene_grid import OFFSET
from scripts.stage45_erb_inputs import AP9_INDEX, OUTPUTS, ORBITS, _irene, _read

ARCHIVE = OUTPUTS / "irene_mission_20261213"
BATCH = {"HEO": 32, "LEO": 64, "GEO": 128}


def schedule(orbit, duration):
    period = model._period(orbit)
    widths = cell_widths(orbit)
    step = period / int(widths.sum())
    starts = np.cumsum(widths) - widths
    turns = floor(duration / period)
    ids, _ = turn_design(turns, 512)
    tail = (turns * widths.sum() + starts) * step
    dt = np.minimum(widths * step, duration - tail)
    valid = dt > 0
    return ids, widths * step, tail[valid] + dt[valid] / 2, dt[valid]


def archived(name, orbit, epoch, ids):
    """Read original 1PtDiff rows, validating UTC, GEO, units, grids and species."""
    widths = cell_widths(orbit)
    n = int(widths.sum())
    phase = 8 * np.cumsum(widths) - 4 * widths
    batch = BATCH[name]
    chunks = {key: [] for key in SPECIES}
    checksums = []
    for j in range(0, len(ids), batch):
        chosen = ids[j : j + batch]
        order = chosen.argsort()
        ticks = (chosen[order, None] * (8 * n) + phase).ravel()
        pos = model._peak_positions(orbit, n, epoch, ticks)
        for key, db in (("proton", "AP9"), ("electron", "AE9")):
            path = ARCHIVE / f"{name}-{j}-{batch}-{db}"
            samples = read_irene_samples(path, db, pos, SPECIES[key][0], differential=True)
            checksums.append((samples.flux_sha256, samples.adiabat_sha256))
            y = model._MissionIntegral(*SPECIES[key])._expand(samples, len(pos))
            chunks[key].append(y.reshape(batch, len(widths), -1)[order.argsort()])
    return {key: np.vstack(v) for key, v in chunks.items()}, _signature(checksums)


def query(orbit, epoch, times):
    pos = model._positions_at_seconds(orbit, epoch, times)
    raw = run_irene(pos, model.AP9_KNOTS_MEV, model.AE9_KNOTS_MEV, workers=2)
    return {
        key: model._MissionIntegral(*grids)._expand(s, len(pos))
        for (key, grids), s in zip(SPECIES.items(), raw, strict=True)
    }


def reduce_turns(values, dt, ids, period, seconds, tail, tail_dt, tail_flux):
    """Keep local peak brackets inside each sampled revolution, with no gap weights."""
    complete = floor(seconds / period)
    if not len(ids) or ids[0] < 0 or ids[-1] >= complete or np.any(np.diff(ids) <= 0):
        raise ValueError("Invalid selected turn index or order.")
    if (
        not len(dt)
        or np.any(dt <= 0)
        or not isclose(dt.sum(), period, rel_tol=1e-12)
        or values.ndim != 3
        or values.shape[:2] != (len(ids), len(dt))
        or tail_flux.shape != (len(tail), values.shape[2])
        or tail_dt.shape != tail.shape
        or np.any(tail_dt <= 0)
        or not np.allclose(
            tail - tail_dt / 2,
            complete * period + np.cumsum(tail_dt) - tail_dt,
            rtol=0,
            atol=1.0e-5,
        )
    ):
        raise ValueError("Missing or incomplete revolutions.")
    weight = complete / len(ids)
    if not isclose(weight * len(ids) * dt.sum() + tail_dt.sum(), seconds, rel_tol=1e-12):
        raise ValueError("Selected turns and tail do not represent the full duration.")
    y = np.vstack((values.reshape(-1, values.shape[-1]), tail_flux))
    fluence = weight * (dt @ values.sum(axis=0)) + tail_dt @ tail_flux
    phase = np.cumsum(dt) - dt / 2
    edges = np.r_[0.0, phase, period]
    neighbors = np.lib.stride_tricks.sliding_window_view(edges, 3)
    triples = (ids[:, None, None] * period + neighbors).reshape(-1, 3)
    if len(tail):
        end = np.r_[complete * period, tail, seconds]
        triples = np.vstack((triples, np.lib.stride_tricks.sliding_window_view(end, 3)))
    peak = y.max(axis=0)
    active = peak > 0
    brackets = model._PeakBrackets(len(peak))
    brackets.triples[active] = triples[y.argmax(axis=0)[active]]
    return fluence, peak, brackets.instants(seconds)


def designs_for(name, orbit, seconds, ids, fresh, count=128):
    if not fresh:
        return ids, {
            (n, b): select(orbit, ids, n, b)
            for n in (128, 256, 512)
            for b in (False, True)
            if n < 512 or not b
        }
    if name == "GEO":
        chosen = np.sort(ids[:count])
    else:
        pool = np.arange(floor(seconds / model._period(orbit)))
        chosen = pool[select(orbit, pool, count, True)]
    return chosen, {(count, name != "GEO"): np.arange(count)}


def experiment(name, fresh=False, count=128):
    start = monotonic()
    cfg, epoch, seconds = _setup(name)
    orbit = cfg.orbit
    period = model._period(orbit)
    ids, dt, tail, tail_dt = schedule(orbit, seconds)
    ids, designs = designs_for(name, orbit, seconds, ids, fresh, count)
    if fresh:
        times = ids[:, None] * period + (np.cumsum(dt) - dt / 2)
        print(name, "native rows", times.size + len(tail), flush=True)
        raw = query(orbit, epoch, np.r_[times.ravel(), tail])
        source = {k: y[: times.size].reshape(*times.shape, -1) for k, y in raw.items()}
        tail_flux = {k: y[times.size :] for k, y in raw.items()}
        digest = None
    else:
        print(name, "archive", len(ids) * len(dt), flush=True)
        source, digest = archived(name, orbit, epoch, ids)
        print(name, "tail", len(tail), flush=True)
        tail_flux = query(orbit, epoch, tail)
    utc = model._utc_peak_times(seconds, OFFSET)
    cases = []
    probes = []
    for (count, balanced), indices in designs.items():
        spectra = {}
        local = []
        for key, (_, axis) in SPECIES.items():
            total, peak, extra = reduce_turns(
                source[key][indices],
                dt,
                ids[indices],
                period,
                seconds,
                tail,
                tail_dt,
                tail_flux[key],
            )
            spectra[key] = dict(x=list(axis), mission_fluence=total.tolist(), maximum_flux=peak)
            local.append(extra)
        probes.append(np.unique(np.concatenate([utc, *local])))
        cases.append(
            dict(
                turns=ids[indices].tolist(),
                count=count,
                balanced=balanced,
                rows=count * len(dt) + len(tail),
                probes=len(probes[-1]),
                spectra=spectra,
            )
        )
    union = np.unique(np.concatenate(probes))
    print(name, "independent peak probes, union", len(union), flush=True)
    extra_flux = query(orbit, epoch, union)
    for case, times in zip(cases, probes, strict=True):
        rows = np.searchsorted(union, times)
        for key, item in case["spectra"].items():
            item["maximum_flux"] = np.maximum(
                item["maximum_flux"], extra_flux[key][rows].max(axis=0)
            ).tolist()
    return dict(
        name=name,
        orbit=asdict(orbit),
        epoch=epoch,
        seconds=seconds,
        per_turn=len(dt),
        native_seconds=monotonic() - start if fresh else None,
        archive_sha256=digest,
        offset=OFFSET,
        cases=cases,
        normative_export_allowed=False,
    )


def validated_cases(data):
    name = data["name"]
    cfg, epoch, seconds = _setup(name)
    if data["orbit"] != asdict(cfg.orbit) or data["seconds"] != seconds or data["epoch"] != epoch:
        raise ValueError("Mission mismatch")
    ids, dt, tail, _ = schedule(cfg.orbit, seconds)
    ids, designs = designs_for(
        name, cfg.orbit, seconds, ids, data["archive_sha256"] is None, data["cases"][0]["count"]
    )
    for (count, balanced), case in zip(designs, data["cases"], strict=True):
        if (
            case["count"] != count
            or case["balanced"] != balanced
            or case["turns"] != ids[designs[count, balanced]].tolist()
            or case["rows"] != count * len(dt) + len(tail)
            or data["per_turn"] != len(dt)
            or data["offset"] != OFFSET
            or case["probes"] < len(model._utc_peak_times(seconds, OFFSET))
        ):
            raise ValueError("Unexpected selection, weights grid or probe count.")
    return data["cases"]


def paired_case(fresh, archived_data):
    """Independent check of the LEO estimator: two complete estimates, equal weight."""
    if fresh["name"] != "LEO" or archived_data["name"] != "LEO":
        raise ValueError("Expected LEO studies.")
    (a,) = validated_cases(fresh)
    b = validated_cases(archived_data)[-1]
    if a["count"] != 512 or b["count"] != 512 or not a["balanced"] or b["balanced"]:
        raise ValueError("Expected two different 512-turn designs.")
    spectra = {}
    for key in SPECIES:
        x, y = a["spectra"][key], b["spectra"][key]
        if x["x"] != y["x"]:
            raise ValueError("Mismatched paired energy grid.")
        spectra[key] = dict(
            x=x["x"],
            maximum_flux=np.maximum(x["maximum_flux"], y["maximum_flux"]).tolist(),
            mission_fluence=np.mean([x["mission_fluence"], y["mission_fluence"]], axis=0).tolist(),
        )
    return dict(count=len(set(a["turns"]) | set(b["turns"])), balanced="paired", spectra=spectra)


def compare_cases(data, paired=None):
    name = data["name"]
    cases = validated_cases(data) if paired is None else [paired_case(data, paired)]
    return compare_designs(name, cases, (2, 1))


def compare_designs(name, cases, scales):
    cfg, _, seconds = _setup(name)
    tables = replace(
        load_normative_shielding_tables(include_hze=False),
        mission_gl4=LocalMissionGL4.for_config(cfg),
    )
    matrix = _read(OUTPUTS / "irene_43_matrix_v3.json", AP9_INDEX)
    results = []
    for scale in scales:
        key = matrix["runs"][name + str(scale)]
        run = _read(OUTPUTS / f"irene_43_{name}_{scale}_v3.json", key, canonical=True)
        if scale == 2:
            _irene(run, name)
        if (
            run["orbit"] != asdict(cfg.orbit)
            or run["mission"] != asdict(cfg.mission)
            or run["model"] != model.IreneMissionErbModel.version
            or run["scale"] != scale
        ):
            raise ValueError("Invalid reference")
        ref = _sources(name, run["spectra"])
        for case in cases:
            stats = compare_spectra(dict(seconds=seconds, spectra=case["spectra"]), ref, tables)
            stats["within_fast_target"] = {
                kind: fast_acceptable([r for r in stats["comparisons"] if r["kind"] == kind])
                for kind in stats["by_mode"]
            }
            results.append(
                dict(
                    reference_scale=scale,
                    reference_sha256=key,
                    count=case["count"],
                    balanced=case["balanced"],
                    **stats,
                )
            )
            print(
                name,
                scale,
                case["count"],
                case["balanced"],
                [(k, v["integral_pct"], v["channel_pct"]) for k, v in stats["by_mode"].items()],
                flush=True,
            )
    return results


def fast_project(name, cache):
    """Recompute the current engineering default, including both LEO selections."""
    cfg, _, _ = _setup(name)
    cfg = replace(
        cfg, irene_fast=True, irene_full_mission=False, mission_grid_v3=True,
        irene_fast_group=fast_irene_group(cfg.orbit),
    )
    with local_cache(cache), erb_workers(6):
        run = model.IreneMissionErbModel().calculate(ErbModelInput(cfg))
    metadata = dict(run.method_metadata)
    spectra = {}
    for product in run.products:
        if product.kind.value not in ("maximum_flux", "mission_fluence"):
            continue
        s = product.spectrum
        spectra.setdefault(s.particle.value, {"x": list(s.x)})[product.kind.value] = list(s.y)
    case = dict(count=int(metadata["irene_selected_turns"]),
                balanced=metadata["irene_turn_selection"], spectra=spectra)
    return dict(name=name, group=cfg.irene_fast_group, metadata=metadata,
                candidate_sha256=_signature(case), results=compare_designs(name, [case], (2,)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--orbit", nargs="+", choices=ORBITS, default=ORBITS)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument(
        "--pair-archive", type=Path, help="LEO_turns.json from the archive comparison."
    )
    parser.add_argument(
        "--fresh", action="store_true", help="Recompute selected turns from the full pool."
    )
    parser.add_argument("--count", type=int, choices=(128, 256, 512))
    parser.add_argument("--fast-project", action="store_true", help="Check the current fast default.")
    parser.add_argument("--cache-dir", type=Path, help="Trusted local cache for --fast-project.")
    args = parser.parse_args()
    if args.fast_project:
        if args.fresh or args.compare_only or args.count is not None or args.pair_archive:
            parser.error("--fast-project selects the production design without overrides")
        for name in args.orbit:
            output = args.folder / f"{name}_fast.json"
            if output.exists():
                raise FileExistsError(output)
            write_new_json_report(output, fast_project(name, args.cache_dir))
        return
    if args.cache_dir:
        parser.error("--cache-dir requires --fast-project")
    paired = None
    pair_sha = None
    if args.pair_archive:
        if not args.compare_only or args.orbit != ["LEO"]:
            parser.error("--pair-archive requires --compare-only --orbit LEO")
        paired = json.loads(args.pair_archive.read_bytes())
        pair_sha = paired.pop("sha256")
        if _signature(paired) != pair_sha:
            raise ValueError("Invalid archive digest")
    for name in args.orbit:
        path = args.folder / f"{name}_turns.json"
        if args.compare_only:
            data = json.loads(path.read_bytes())
            signature = data.pop("sha256")
            if _signature(data) != signature or data["name"] != name:
                raise ValueError("Incompatible orbit sample")
            write_new_json_report(
                args.folder / (f"{name}_paired.json" if paired else f"{name}_comparison.json"),
                dict(
                    sha256_of_input=signature,
                    paired_sha256=pair_sha,
                    results=compare_cases(data, paired),
                ),
            )
            continue
        if path.exists():
            raise FileExistsError(path)
        result = experiment(name, args.fresh, args.count or 128)
        write_new_json_report(path, dict(result, sha256=_signature(result)))
        print(path, "saved", flush=True)


if __name__ == "__main__":
    main()
