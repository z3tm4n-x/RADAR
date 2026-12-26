"""Replay the three Stage 4 IRENE Mean missions offline, without touching checkpoints."""
from __future__ import annotations

import argparse
import json
from math import floor, fsum, isclose
from pathlib import Path
from typing import Any

import numpy as np

from radar.erb.irene import _period
from radar.erb.irene_mission import cell_widths
from radar.report_io import write_new_json_report
from scripts import check_irene_full as full
from scripts.check_irene_mean_al import DEPTHS, transport

Record = dict[str, Any]
BLOCKS = {"GEO": 5, "HEO": 95, "LEO": 291}
ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError)


def _match(path: Path, expected: Record) -> str:
    digest = full._signature(expected)
    if full._signature(json.loads(path.read_bytes())) != digest:
        raise ValueError(f"{path.name} differs from offline replay")
    return digest


def _time(name: str, scale: int, meta: Record) -> Record:
    cfg, epoch, duration = full._setup(name)
    period = _period(cfg.orbit)
    turns = floor(duration / period)
    tail = duration - turns * period
    widths = cell_widths(cfg.orbit)
    ends = np.cumsum(widths) * (period / int(widths.sum()))
    # Each included cell has a left edge strictly before the end of the mission.
    clipped = int(np.searchsorted(ends, tail, side="left")) + 1
    rows = int(meta["irene_total_samples"])
    seconds = float(meta["irene_quadrature_weight_sum_s"])
    if (not 0 < tail < period or rows != scale * (turns * len(widths) + clipped)
            or not isclose(seconds - turns * period, tail, rel_tol=0, abs_tol=1e-5)
            or int(meta["irene_blocks"]) != BLOCKS[name]):
        raise ValueError("Unexpected block count, mission time or fractional turn")
    return dict(epoch_mjd=epoch, duration_s=duration, weight_sum_s=seconds, rows=rows,
                complete_turns=turns, tail_s=tail, tail_rows=clipped * scale,
                last_cell_s=(tail - (float(ends[clipped - 2]) if clipped > 1 else 0)) / scale)


def _grid(folder: Path, name: str, scale: int, info: Record) -> Record | None:
    label = f"{name}-{scale}"
    paths = sorted((folder / label).glob("*.json"))
    files = [folder / f"{label}-{suffix}.json" for suffix in ("incident", "al")]
    info.update(blocks=len(paths), expected_blocks=BLOCKS[name])
    # Two workers may publish i+1 while i is still running. Only a single trailing
    # out-of-order block is possible; it cannot contribute until the gap closes.
    waiting = (len(paths) < BLOCKS[name] and len(paths) > 0
               and paths[-1].name == f"{len(paths):04d}.json")
    prefix = paths[:-1] if waiting else paths
    if len(paths) > BLOCKS[name] or any(p.name != f"{i:04d}.json" for i, p in enumerate(prefix)):
        raise ValueError(f"Gap or unexpected block in {label}")
    try:
        # Also replays every existing prefix block before encountering the first missing one.
        result = full.aggregate(folder, name, scale)
    except FileNotFoundError as exc:
        if any(f.exists() for f in files) or len(paths) == BLOCKS[name]:
            raise ValueError(f"Incomplete input for {label}") from exc
        gap = Path(str(exc.filename))
        info.update(audit_status="PENDING", missing_block=gap.name,
                    verified_prefix_blocks=int(gap.stem))
        if waiting and len(prefix) == int(gap.stem):
            info["unverified_trailing_block"] = paths[-1].name
        return None
    info.update(_time(name, scale, result["metadata"]))
    info["blocks"] = BLOCKS[name]
    missing = [p.name for p in files if not p.exists()]
    if files[0].exists():
        info["incident_sha256"] = _match(files[0], result)
    if files[1].exists():
        result["layers"] = transport(name, result["spectra"])
        info["al_sha256"] = _match(files[1], result)
    if missing:
        info.update(audit_status="PENDING", missing_reports=missing)
        return None
    info.update(audit_status="VERIFIED")
    return result


def _state(items: list[str]) -> str:
    return "INVALID" if "INVALID" in items else "PENDING" if "PENDING" in items else "VERIFIED"


def _channels(base: Record, refined: Record, delta: Record) -> list[Record]:
    """Signed impact = (base - refined) * width, as in Spectrum1D.integral_conserved."""
    x, edges = refined["x"], refined.get("edges")
    if edges is None:
        weights = [(x[min(i + 1, len(x) - 1)] - x[max(0, i - 1)]) / 2 for i in range(len(x))]
    else:
        weights = [b - a for a, b in zip(edges, edges[1:])]
    for data in (base, refined):
        area = fsum(v * w for v, w in zip(data["y"], weights, strict=True))
        if not isclose(area, data["integral"], rel_tol=1e-12):
            raise ValueError("Channel weights do not reproduce the spectrum integral")
    failed = set(delta["failed_energies_mev"])
    total = refined["integral"]
    details = []
    for e, a, b, w in zip(x, base["y"], refined["y"], weights, strict=True):
        if e not in failed:
            continue
        impact = (a - b) * w
        details.append(dict(energy_mev=e, base=a, refined=b, absolute_delta=abs(a - b),
                            percent=abs(a - b) / b * 100 if b else None,
                            weight_mev=w, signed_integral_delta=impact,
                            signed_percent_of_refined_integral=impact / total * 100 if total else None))
    return details


def _orbit(folder: Path, name: str, info: Record) -> Record | None:
    grids: list[Record] = []
    info["grids"] = {}
    for scale in (1, 2):
        entry: Record = {}
        info["grids"][str(scale)] = entry
        try:
            result = _grid(folder, name, scale, entry)
            if result is not None:
                grids.append(result)
        except ERRORS as exc:
            entry.update(audit_status="INVALID", error=str(exc))
    info["audit_status"] = _state([g["audit_status"] for g in info["grids"].values()])
    if len(grids) != 2:
        return None
    path = folder / f"{name}-check.json"
    if not path.exists():
        info.update(audit_status="PENDING", missing_report=path.name)
        return None
    try:
        check = full.check_grids(grids[0], grids[1])
        info["check_sha256"] = _match(path, check)
        info.update({k: v for k, v in check.items() if k != "layers"})
        layers: Record = check["layers"]
        for depth, layer in layers.items():
            for label, delta in layer.items():
                a, b = (grid["layers"][depth][label] for grid in grids)
                delta["unit"] = b["unit"]
                delta["failed_channels"] = _channels(a, b, delta)
        return layers
    except ERRORS as exc:
        info.update(audit_status="INVALID", error=str(exc))
        return None


def audit(folder: Path) -> Record:
    """Keep replay integrity, numerical convergence and qualification independent."""
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    orbits: Record = {}
    pairs: list[Record] = []
    for name in BLOCKS:
        info: Record = {}
        orbits[name] = info
        layers = _orbit(folder, name, info)
        for depth in DEPTHS:
            for particle in full.SPECIES:
                for kind in ("maximum_flux", "mission_fluence"):
                    row: Record = dict(orbit=name, depth_g_cm2=depth, particle=particle,
                                       kind=kind, audit_status=info["audit_status"])
                    pairs.append(row)
                    if layers is None:
                        continue
                    delta = layers[f"{depth:g}"][f"{particle} {kind}"]
                    change = delta["integral_percent"]
                    row.update(delta)
                    row["integral_status"] = (
                        "UNSCORED" if delta["base"] == delta["refined"] == 0 else
                        "FAILED" if change is None or change >= 1 else "PASSED"
                    )
    return dict(
        status="INCOMPLETE", normative_export_allowed=False,
        audit_status=_state([o["audit_status"] for o in orbits.values()]),
        orbits=orbits, pairs=pairs, expected_pairs=len(pairs),
        verified_pairs=sum("integral_status" in row for row in pairs),
        unscored_joint_zeros=sum(row.get("integral_status") == "UNSCORED" for row in pairs),
        failed_integrals=sum(row.get("integral_status") == "FAILED" for row in pairs),
        pairs_with_failed_channels=sum(row.get("failed_nodes", 0) > 0 for row in pairs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.resolve().is_relative_to(args.folder.resolve()):
        parser.error("Keep the audit outside the checkpoint directory.")
    report = audit(args.folder)
    if args.output:
        write_new_json_report(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "pairs" or not args.output},
                     sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit({"VERIFIED": 0, "PENDING": 2, "INVALID": 1}[report["audit_status"]])
