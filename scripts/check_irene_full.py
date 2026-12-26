"""Reproducible, resumable Stage 4 IRENE Mean runs; never sample a subset of turns."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import tempfile
from time import monotonic, sleep
from typing import Any

import numpy as np

from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE
from radar.core.project import CalculationConfig, OrbitConfig
from radar.core.types import AssessmentMode, Particle
from radar.erb import irene as model
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene_cli import run_irene, verify_installation
from radar.erb.irene_io import IRENE_VERSION
from radar.erb.irene_mission import MissionBlock, mission_blocks
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import build_stage4_reference_config
from scripts.check_erb_sampling import SCENARIOS, compare

Record = dict[str, Any]
SPECIES = {
    "proton": (model.AP9_KNOTS_MEV, model.AP9_MEV),
    "electron": (model.AE9_KNOTS_MEV, model.AE9_MEV),
}
SCHEMA = "radar.irene.mean.mission.cells.v1"
# This protocol records only quadrature midpoints. Never relabel archived
# measurements as including the v2 UTC peak probes.
MIDPOINT_VERSION = model.IreneMissionErbModel.midpoint_version


def _signature(data: object) -> str:
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _refine(orbit: OrbitConfig, epoch: float, block: MissionBlock) -> MissionBlock:
    mid = (block.positions[:, 0] - epoch) * 86400
    half = block.seconds / 2
    times = np.column_stack((mid - half / 2, mid + half / 2)).ravel()
    return MissionBlock(model._positions_at_seconds(orbit, epoch, times), np.repeat(half, 2))


def _key(name: str, scale: int, index: int, block: MissionBlock) -> Record:
    return dict(schema=SCHEMA, version=MIDPOINT_VERSION,
                orbit=name, scale=scale, index=index, rows=len(block.seconds),
                seconds=float(block.seconds.sum()), grids=_signature(SPECIES),
                positions=sha256(block.positions.tobytes()).hexdigest(),
                weights=sha256(block.seconds.tobytes()).hexdigest())


def _load(path: Path, key: Record) -> Record:
    stored: Record = json.loads(path.read_bytes())
    digest = stored.pop("sha256")
    if digest != _signature(stored) or stored["key"] != key:
        raise ValueError(f"Damaged or incompatible IRENE mission block: {path}")
    return stored


def _part(path: Path, key: Record, block: MissionBlock) -> Record:
    if path.exists():
        return _load(path, key)
    result: Record = {"key": key}
    pair = run_irene(block.positions, model.AP9_KNOTS_MEV, model.AE9_KNOTS_MEV, workers=2)
    for (name, grids), data in zip(SPECIES.items(), pair, strict=True):
        acc = model._MissionIntegral(*grids)
        acc.observe(data, block.seconds)
        result[name] = dict(peak=acc.peak.tolist(), fluence=acc.fluence.tolist(),
                            flux_sha256=data.flux_sha256, adiabat_sha256=data.adiabat_sha256,
                            diagnostics=dict(acc.diagnostics))
    write_new_json_report(path, dict(result, sha256=_signature(result)))
    return result


def _merge(acc: model._MissionIntegral, part: Record, key: Record) -> None:
    """Reduce only validated paired summaries in time order; probes carry no extra time."""
    peak = np.asarray(part["peak"], dtype=float)
    fluence = np.asarray(part["fluence"], dtype=float)
    n = key["rows"]
    diag = part["diagnostics"]
    if (any(v.shape != acc.grid.shape or not np.isfinite(v).all() or np.any(v < 0)
            for v in (peak, fluence))
            or np.any(fluence > peak * key["seconds"] * (1 + 1e-12))
            or np.any((peak > 0) != (fluence > 0))
            or any(type(v) is not int or not 0 <= v <= n for v in diag.values())
            or sum(diag[k] for k in ("lm_positive_90", "lm_other_90", "lm_fill_90")) != n):
        raise ValueError("Invalid IRENE block reduction.")
    for label, digest in (("flux", acc.flux_files), ("adiabat", acc.adiabat_files)):
        raw = bytes.fromhex(part[label + "_sha256"])
        if len(raw) != 32:
            raise ValueError("Invalid IRENE file digest.")
        digest.update(raw)
    acc.diagnostics.update(diag)
    acc.rows += n
    acc.fluence += fluence
    np.maximum(acc.peak, peak, out=acc.peak)


def _setup(name: str) -> tuple[CalculationConfig, int, float]:
    cfg = build_stage4_reference_config(SCENARIOS[name], AssessmentMode.CUMULATIVE,
                                        profile=DEFAULT_ENGINEERING_PROFILE)
    epoch = (date(cfg.mission.launch_year, 1, 1) - date(1858, 11, 17)).days
    return cfg, epoch, cfg.mission.lifetime_years * ERB_SECONDS_PER_YEAR


def _receive(path: Path, key: Record, timeout: int) -> Record:
    """Wait only for an active producer; never skip or fabricate a missing block."""
    deadline = monotonic() + timeout
    while True:
        try:
            return _load(path, key)
        except (FileNotFoundError, json.JSONDecodeError):
            if monotonic() >= deadline:
                raise
            sleep(min(5., max(0., deadline - monotonic())))


def aggregate(folder: Path, name: str, scale: int, timeout: int = 0) -> Record:
    """Recreate all trajectory keys offline. A partial directory is never a mission."""
    if scale not in (1, 2):
        raise ValueError("Invalid time refinement.")
    cfg, epoch, duration = _setup(name)
    accs = {k: model._MissionIntegral(*grids) for k, grids in SPECIES.items()}
    right = 0.
    durations = []
    for i, block in enumerate(mission_blocks(cfg.orbit, epoch, duration)):
        if scale == 2:
            block = _refine(cfg.orbit, epoch, block)
        path = folder / f"{name}-{scale}" / f"{i:04d}.json"
        key = _key(name, scale, i, block)
        part = _receive(path, key, timeout)
        dt = block.seconds
        times = (block.positions[:, 0] - epoch) * 86400
        ends = times + dt / 2
        if (not len(dt) or not np.isfinite(block.positions).all() or np.any(dt <= 0)
                or not np.allclose(times - dt / 2, np.r_[right, ends[:-1]], rtol=0, atol=1e-5)):
            raise ValueError("IRENE mission gap or overlap.")
        right = float(ends[-1])
        durations.append(key["seconds"])
        for species, acc in accs.items():
            _merge(acc, part[species], key)
    elapsed = fsum(durations)
    if not isclose(right, duration, abs_tol=1e-5, rel_tol=0) or not isclose(
        elapsed, duration, abs_tol=1e-6, rel_tol=1e-12,
    ):
        raise ValueError("Not a full IRENE mission.")
    metadata = dict(irene_window="full_mission", irene_total_samples=str(accs["proton"].rows),
                    irene_quadrature_weight_sum_s=str(elapsed), irene_window_seconds=str(duration),
                    irene_blocks=str(len(durations)), irene_version=IRENE_VERSION)
    spectra = {}
    source = model.IreneMissionErbModel()
    for species, acc in accs.items():
        label = "AP9" if species == "proton" else "AE9"
        metadata.update({f"{label}_irene_{k}": str(v) for k, v in acc.diagnostics.items()})
        metadata[f"{label}_irene_sha256_of_flux_file_digests"] = acc.flux_files.hexdigest()
        metadata[f"{label}_irene_sha256_of_adiabat_file_digests"] = acc.adiabat_files.hexdigest()
        for product in source._products(Particle(species), label, SPECIES[species][1],
                                        acc, duration, tuple(metadata.items())):
            s = product.spectrum
            spectra[species + " " + product.kind.value] = dict(
                x=list(s.x), y=list(s.y), unit=s.y_unit.value, integral=s.integral_conserved(),
            )
    return dict(model=MIDPOINT_VERSION, scale=scale, orbit=asdict(cfg.orbit), mission=asdict(cfg.mission),
                status="INCOMPLETE", normative_export_allowed=False, metadata=metadata, spectra=spectra)


def collect(folder: Path, name: str, scale: int, workers: int = 1) -> None:
    cfg, epoch, duration = _setup(name)
    if scale not in (1, 2) or workers not in (1, 2):
        raise ValueError("Invalid scale or worker count.")
    verify_installation()
    start = monotonic()
    folder = folder / f"{name}-{scale}"
    pending = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, block in enumerate(mission_blocks(cfg.orbit, epoch, duration)):
            if scale == 2:
                block = _refine(cfg.orbit, epoch, block)
            path = folder / f"{i:04d}.json"
            pending.append(pool.submit(_part, path, _key(name, scale, i, block), block))
            if len(pending) >= workers:
                item = pending.pop(0).result()
                j = item["key"]["index"] + 1
                if j == 1 or j % 5 == 0:
                    print(name, scale, j, round(monotonic() - start, 1), flush=True)
        for future in pending:
            future.result()
    print(name, scale, "finished", round(monotonic() - start, 1), flush=True)


def check_grids(coarse: Record, fine: Record) -> Record:
    """Separate numerical evidence from physical qualification, including joint zeros."""
    from scripts.check_irene_mean_al import DEPTHS

    if (coarse["scale"] != 1 or fine["scale"] != 2 or any(
        coarse[k] != fine[k] for k in ("orbit", "mission", "model")
    ) or int(fine["metadata"]["irene_total_samples"]) != 2 * int(
        coarse["metadata"]["irene_total_samples"]
    )):
        raise ValueError("Incompatible IRENE mission grids.")
    layers: Record = {}
    nonzero = joint_zero = failed = unsteady = 0
    for depth in DEPTHS:
        layer = f"{depth:g}"
        changes: Record = {}
        for species in SPECIES:
            for kind in ("maximum_flux", "mission_fluence"):
                name = f"{species} {kind}"
                a, b = (r["layers"][layer][name] for r in (coarse, fine))
                if a.get("edges") != b.get("edges"):
                    raise ValueError("Different energy bin widths.")
                delta = compare(a, b)
                change = delta["integral_percent"]
                if a["integral"] == b["integral"] == 0:
                    joint_zero += 1
                else:
                    nonzero += 1
                    failed += int(change is None or change >= 1)
                unsteady += int(delta["failed_nodes"] > 0)
                changes[name] = dict(base=a["integral"], refined=b["integral"], **delta)
        layers[layer] = changes
    return dict(status="INCOMPLETE", normative_export_allowed=False, orbit=coarse["orbit"],
                mission=coarse["mission"], model=coarse["model"], layers=layers,
                nonzero_integral_pairs=nonzero, unscored_joint_zeros=joint_zero,
                failed_integrals=failed, pairs_with_failed_channels=unsteady,
                scope="Time grid only. Reference: half step. Transport of the incident "
                      "channel envelope, not a simultaneous peak or a Monte Carlo extreme.")


def _save(path: Path, result: Record) -> None:
    if path.exists():
        if _signature(json.loads(path.read_bytes())) != _signature(result):
            raise ValueError(f"Different report already exists: {path}")
    else:
        write_new_json_report(path, result)


def reports(folder: Path, names: list[str], scales: list[int], timeout: int,
            *, run_workers: int | None = None) -> None:
    from scripts.check_irene_mean_al import transport

    previous: dict[str, Record] = {}
    for scale in scales:
        for name in names:
            if run_workers is not None:
                collect(folder, name, scale, run_workers)
            result = aggregate(folder, name, scale, timeout)
            _save(folder / f"{name}-{scale}-incident.json", result)
            print(name, scale, "through Al", flush=True)
            result["layers"] = transport(name, result["spectra"])
            _save(folder / f"{name}-{scale}-al.json", result)
            if scale == 1:
                previous[name] = result
            elif name in previous:
                comparison = check_grids(previous[name], result)
                _save(folder / f"{name}-check.json", comparison)
                print(name, "failed integrals:", comparison["failed_integrals"],
                      "pairs with failed channels:", comparison["pairs_with_failed_channels"],
                      flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--orbit", choices=SCENARIOS, nargs="+", required=True)
    parser.add_argument("--scale", type=int, choices=(1, 2), nargs="+", default=[1, 2])
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--reports-only", action="store_true", help="No IRENE; replay saved blocks.")
    parser.add_argument("--wait-block", type=int, default=0,
                        help="For a concurrent run: maximum seconds to wait per missing block.")
    args = parser.parse_args()
    if args.scale not in ([1], [2], [1, 2]) or args.wait_block < 0:
        parser.error("Use --scale 1, 2 or 1 2 and a nonnegative block timeout.")
    if args.wait_block and not args.reports_only:
        parser.error("--wait-block requires --reports-only.")
    if not args.reports_only:
        # A Windows short-name user TEMP and a Unicode project path can yield
        # a non-ASCII relative path to modelData. Keep native scratch files
        # next to the checkpoints, for this CLI process only.
        args.folder.mkdir(parents=True, exist_ok=True)
        tempfile.tempdir = str(args.folder.resolve())
    reports(args.folder, args.orbit, args.scale, args.wait_block,
            run_workers=None if args.reports_only else args.workers)
