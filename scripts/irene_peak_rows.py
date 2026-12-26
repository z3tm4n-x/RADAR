"""Recover per-channel argmax indices from immutable Stage 4 midpoint summaries."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tempfile

import numpy as np

from radar.erb import irene as model
from radar.erb import irene_cli as cli
from radar.erb.irene_mission import MissionBlock, mission_blocks
from radar.report_io import write_new_json_report
from scripts import check_irene_full as full
from scripts.audit_irene_full import BLOCKS
from scripts.check_irene_full import Record


def winners(folder: Path, name: str, scale: int) -> dict[int, dict[str, list[int]]]:
    """Choose the first largest sample independently on each grid, excluding zeros."""
    parts = []
    for i in range(BLOCKS[name]):
        path = folder / f"{name}-{scale}" / f"{i:04d}.json"
        data = json.loads(path.read_bytes())
        key = data["key"]
        if (data.pop("sha256") != full._signature(data)
                or (key["orbit"], key["scale"], key["index"]) != (name, scale, i)):
            raise ValueError(f"Invalid midpoint block {path}")
        parts.append(data)
    chosen: dict[int, dict[str, list[int]]] = {}
    for sp in full.SPECIES:
        values = np.asarray([p[sp]["peak"] for p in parts])
        indices = values.argmax(axis=0)
        for channel in np.flatnonzero(values.max(axis=0) > 0):
            chosen.setdefault(int(indices[channel]), {}).setdefault(sp, []).append(int(channel))
    return chosen


def recover(path: Path, part: Record, block: MissionBlock, sp: str) -> Record:
    """Keep row numbers only, bound to the exact original grid and native files."""
    key = dict(block=full._signature(part), species=sp)
    knots, grid = full.SPECIES[sp]
    if path.exists():
        cached = full._load(path, key)
        indices = cached.get("indices")
        if (not isinstance(indices, list) or len(indices) != len(grid)
                or any(type(i) is not int or not 0 <= i < len(block.seconds) for i in indices)):
            raise ValueError(f"Invalid IRENE peak indices: {path.name}")
        return cached
    label = "AP9" if sp == "proton" else "AE9"
    p = block.positions
    root = cli._validate_request(p, model.AP9_KNOTS_MEV, model.AE9_KNOTS_MEV)
    with tempfile.TemporaryDirectory(prefix="radar_irene_") as tmp:
        work = Path(tmp)
        np.savetxt(work / "points.csv", p, delimiter=",", fmt="%.12f")
        samples = cli._run_one(root, work, p, label, knots, scenario=None)
    expanded = model._MissionIntegral(knots, grid)._expand(samples, len(p))
    if (samples.flux_sha256 != part[sp]["flux_sha256"]
            or samples.adiabat_sha256 != part[sp]["adiabat_sha256"]
            or not np.array_equal(expanded.max(axis=0), part[sp]["peak"])):
        raise ValueError(f"Native replay mismatch for {path.name}")
    result = dict(key=key, indices=expanded.argmax(axis=0).tolist())
    write_new_json_report(path, dict(result, sha256=full._signature(result)))
    return result


def collect(folder: Path, cache: Path, names: list[str], workers: int) -> None:
    """Re-run only maps and blocks that actually determined at least one channel."""
    jobs = {}
    with ThreadPoolExecutor(max_workers=cli.worker_count(workers)) as pool:
        for name in names:
            cfg, epoch, duration = full._setup(name)
            targets = {s: winners(folder, name, s) for s in (1, 2)}
            for i, block in enumerate(mission_blocks(cfg.orbit, epoch, duration)):
                for scale, selected in targets.items():
                    if i not in selected:
                        continue
                    b = block if scale == 1 else full._refine(cfg.orbit, epoch, block)
                    part = full._load(folder / f"{name}-{scale}" / f"{i:04d}.json",
                                      full._key(name, scale, i, b))
                    for sp in selected[i]:
                        path = cache / f"{name}-{scale}-{i:04d}-{sp}.json"
                        jobs[pool.submit(recover, path, part, b, sp)] = path.name
                for done in [job for job in jobs if job.done()]:
                    done.result()
                    print(jobs.pop(done), flush=True)
        for job in as_completed(jobs):
            job.result()
            print(jobs[job], flush=True)


def locations(folder: Path, cache: Path, name: str, scale: int) -> list[model._PeakBrackets]:
    """Reconstruct the live reducers' winning neighbours without retaining whole tracks."""
    cfg, epoch, duration = full._setup(name)
    selected = winners(folder, name, scale)
    brackets = {sp: model._PeakBrackets(len(g)) for sp, (_, g) in full.SPECIES.items()}
    for i, block in enumerate(mission_blocks(cfg.orbit, epoch, duration)):
        if scale == 2:
            block = full._refine(cfg.orbit, epoch, block)
        key = full._key(name, scale, i, block)
        part = full._load(folder / f"{name}-{scale}" / f"{i:04d}.json", key)
        times = (block.positions[:, 0] - epoch) * 86400
        for sp, tracker in brackets.items():
            channels = np.asarray(selected.get(i, {}).get(sp, []), dtype=np.intp)
            rows = np.empty(0, dtype=np.intp)
            if len(channels):
                path = cache / f"{name}-{scale}-{i:04d}-{sp}.json"
                if not path.is_file():
                    raise FileNotFoundError(path)
                item = recover(path, part, block, sp)
                rows = np.asarray(item["indices"], dtype=np.intp)[channels]
            tracker.update(times, channels, rows)
    return list(brackets.values())
