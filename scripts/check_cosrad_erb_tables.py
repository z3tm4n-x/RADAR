"""Offline test of COSRAD ERB table-generation hypotheses; no production dispatch."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from math import radians
from pathlib import Path

import numpy as np

from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM
from radar.erb.irbem import AE8_LIMITS, AP8_LIMITS, historical_tracks
from radar.erb.model import AE8_AP8_ELECTRON_ENERGIES_MEV, AE8_AP8_PROTON_ENERGIES_MEV
from radar.erb.orbit import ErbOrbitSample
from radar.erb.radbelt import RADBELT_LOG_BIN_RATIO, RadbeltAscMap
from radar.erb.resources import load_ae8_ap8_radbelt_maps
from radar.validation.report_io import write_new_json_report

HEIGHTS = (
    200,
    250,
    316,
    400,
    500,
    630,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3160,
    4000,
    5000,
    6300,
    8000,
    10000,
    12500,
    16000,
    20000,
    25000,
    31600,
    40000,
    50000,
    63000,
    80000,
)
LATITUDES = tuple(range(-90, 91, 6))
LONGITUDES = tuple(range(0, 360, 6))
GRID = {"P": AE8_AP8_PROTON_ENERGIES_MEV, "E": AE8_AP8_ELECTRON_ENERGIES_MEV}


def read_table(raw: bytes, particle: str) -> np.ndarray:
    rows = np.loadtxt(BytesIO(raw), ndmin=2)
    heights = HEIGHTS[1:] if particle == "E" else HEIGHTS
    expected = np.array([(h, b) for h in heights for b in LATITUDES])
    if rows.shape != (len(expected), len(GRID[particle]) + 2):
        raise ValueError("Unexpected COSRAD table size.")
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    if not np.array_equal(rows[:, :2], expected):
        raise ValueError("Missing, duplicate or unrecognized COSRAD geographic node.")
    if not np.isfinite(rows).all() or (rows[:, 2:] < 0).any():
        raise ValueError("Invalid COSRAD density.")
    return rows[:, 2:].reshape(len(heights), len(LATITUDES), -1)


def read_reference(directory: Path) -> tuple[dict, dict]:
    tables = {}
    hashes = {}
    for particle in GRID:
        for suffix in ("I", "IM", "A", "AM"):
            key = particle + suffix
            names = [p for p in directory.iterdir() if p.name.upper() == f"TAB_{key}.DAT"]
            if len(names) != 1:
                raise ValueError(f"Expected exactly one TAB_{key}.DAT.")
            raw = names[0].read_bytes()
            hashes[key] = sha256(raw).hexdigest()
            tables[key] = read_table(raw, particle)
    return tables, hashes


def field_grid(epoch: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Legacy hypothesis passes printed coordinates directly as geodetic inputs."""
    nodes = [(h, b, lon) for h in HEIGHTS for b in LATITUDES for lon in LONGITUDES]
    if epoch is not None:
        from importlib.metadata import version
        import radbelt

        if version("radbelt") != "0.1.8":
            raise ValueError("The diagnostic expects NASA radbelt 0.1.8.")
        height, latitude, longitude = np.array(nodes).T
        coords = np.column_stack(radbelt.igrf(longitude, latitude, height, epoch))
        return coords, coords
    a, b = historical_tracks(
        tuple(
            ErbOrbitSample(EARTH_REFERENCE_RADIUS_KM + h, radians(90 - lat), radians(lon))
            for h, lat, lon in nodes
        )
    )
    return np.column_stack((a.shell, a.ratio)), np.column_stack((b.shell, b.ratio))


def intervals(particle: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    labels = np.array(GRID[particle])
    edges = np.append(labels, labels[-1] * RADBELT_LOG_BIN_RATIO)
    centers = edges / np.sqrt(RADBELT_LOG_BIN_RATIO)
    return {
        "forward": (edges[:-1], edges[1:]),
        "centered": (centers[:-1], centers[1:]),
        "narrow": (labels - 0.001, labels + 0.001),
        "one_percent": (labels * 0.99, labels * 1.01),
    }


def metrics(predicted: np.ndarray, reference: np.ndarray) -> dict:
    if predicted.shape != reference.shape or not np.isfinite(predicted).all():
        raise ValueError("Expected finite paired cells.")
    positive = reference > 0
    rel = np.abs(predicted[positive] / reference[positive] - 1.0)
    return {
        "cells": reference.size,
        "positive": len(rel),
        "both_zero": int(((reference == 0) & (predicted == 0)).sum()),
        "missed": int((positive & (predicted == 0)).sum()),
        "extra": int((~positive & (predicted > 0)).sum()),
        "within_1pct": int((rel < 0.01).sum()),
        "within_10pct": int((rel < 0.1).sum()),
        "median_abs_percent": float(100 * np.median(rel)) if len(rel) else None,
        "l1_percent": float(100 * np.abs(predicted - reference).sum() / reference.sum())
        if len(rel)
        else None,
    }


def reduce_longitude(density: np.ndarray) -> dict[str, np.ndarray]:
    """The duplicate-endpoint choices are tests, NOT normal orbit weights."""
    count = density.shape[2]
    total = density.sum(axis=2)
    return {
        "mean60": total / count,
        "mean61_0": (total + density[:, :, 0]) / (count + 1),
        "mean61_180": (total + density[:, :, count // 2]) / (count + 1),
        "peak": density.max(axis=2),
    }


def locations(table: RadbeltAscMap, coords: np.ndarray, particle: str) -> tuple:
    shape = (len(HEIGHTS), len(LATITUDES), len(LONGITUDES))
    if coords.shape != (np.prod(shape), 2):
        raise ValueError("Invalid magnetic grid.")
    c = coords.reshape(*shape, 2)[int(particle == "E") :]
    shell, ratio = c[..., 0], c[..., 1]
    lo, hi = AP8_LIMITS if particle == "P" else AE8_LIMITS
    valid = (
        np.isfinite(c).all(-1)
        & (shell >= lo)
        & (shell <= hi)
        & (ratio > 0)
        & (ratio < 1 + np.iinfo(np.int32).max / table.descriptor[5])
    )
    return shell, ratio, valid


def evaluate(table: RadbeltAscMap, coords: np.ndarray, particle: str) -> tuple:
    """Reconstruct finite differences from native integral maps before averaging."""
    shell, ratio, valid = locations(table, coords, particle)
    bands = intervals(particle)
    energy = np.unique(np.concatenate(list(bands.values())).ravel())
    # No evaluation outside the input envelope used by the experimental profile.
    emin, emax = (0.1, 300.0) if particle == "P" else (0.05, 7.0)
    energy = energy[(energy >= emin) & (energy <= emax)]
    grid = tuple(energy.tolist())
    integral = np.full((*valid.shape, len(grid)), np.nan)
    for i, j, k in zip(*np.nonzero(valid), strict=True):
        logs = table.log_integral_flux_gt_e(
            l_shell=float(shell[i, j, k]),
            b_over_b0=float(ratio[i, j, k]),
            energies_mev=grid,
        )
        integral[i, j, k] = [10.0**x if x > 0.0 else 0.0 for x in logs]
    return energy, integral, valid


def diagnostic_bin(lower: np.ndarray, upper: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Test the legacy RADBELT convention, not the signed v5 dose input."""
    return np.where(upper == 0.0, 0.0, np.abs(lower - upper) / width)


def assess(
    table: RadbeltAscMap,
    coords: np.ndarray,
    particle: str,
    mean: np.ndarray,
    peak: np.ndarray,
    common: np.ndarray,
) -> tuple[dict, dict]:
    energies, integral, valid = evaluate(table, coords, particle)
    coverage = valid.all(axis=2) & common
    bands = intervals(particle)
    masks = {key: (a >= energies[0]) & (b <= energies[-1]) for key, (a, b) in bands.items()}
    shared = np.logical_and.reduce(list(masks.values()))
    result = {
        "locations": valid.size,
        "valid": int(valid.sum()),
        "rings": coverage.size,
        "complete_rings": int(valid.all(axis=2).sum()),
        "compared_rings": int(coverage.sum()),
        "forward_labels_mev": np.array(GRID[particle])[masks["forward"]].tolist(),
        "empty_rings": int((~valid.any(2)).sum()),
        "shared_labels_mev": np.array(GRID[particle])[shared].tolist(),
        "energy_tests": {},
    }
    forward = {}
    for method, (a, b) in bands.items():
        use = masks[method]
        lower = integral[..., np.searchsorted(energies, a[use])]
        upper = integral[..., np.searchsorted(energies, b[use])]
        density = diagnostic_bin(lower, upper, b[use] - a[use])
        stats = {}
        reduced = reduce_longitude(density)
        for op, prediction in reduced.items():
            ref = peak if op == "peak" else mean
            stats[op] = metrics(prediction[coverage][:, shared[use]], ref[coverage][:, shared])
        result["energy_tests"][method] = stats
        if method != "forward":
            continue
        result["rising_pairs"] = int((upper > lower).sum())
        result["zero_upper_with_positive_lower"] = int(((upper == 0) & (lower > 0)).sum())
        result["forward"] = {}
        result["swapped_reference"] = {}
        for op, prediction in reduced.items():
            ref = peak if op == "peak" else mean
            result["forward"][op] = breakdown(prediction, ref, coverage, use, particle)
            forward[op] = (prediction[coverage], ref[coverage][:, use])
            other = mean if op == "peak" else peak
            result["swapped_reference"][op] = metrics(prediction[coverage], other[coverage][:, use])
    return result, forward


def phase_order(low: tuple, high: tuple) -> dict:
    """Test I = MIN and A = MAX only on cells where the printed states differ."""
    modeled = np.sign(low[0] - high[0])
    printed = np.sign(low[1] - high[1])
    return {
        "distinct": int((printed != 0).sum()),
        "same_order": int((modeled * printed > 0).sum()),
        "opposite": int((modeled * printed < 0).sum()),
        "tied_model": int(((printed != 0) & (modeled == 0)).sum()),
    }


def breakdown(
    prediction: np.ndarray, ref: np.ndarray, coverage: np.ndarray, use: np.ndarray, particle: str
) -> dict:
    heights = np.array(HEIGHTS[int(particle == "E") :])[:, None]
    selected = ref[:, :, use]
    result = {
        "complete": metrics(prediction[coverage], selected[coverage]),
        "excluded_energy_positive": int((ref[:, :, ~use] > 0).sum()),
        "excluded_geography_positive": int((selected[~coverage] > 0).sum()),
    }
    for key, segment in (
        ("up_to_1000", heights <= 1000),
        ("1000_to_25000", (heights > 1000) & (heights <= 25000)),
        ("above_25000", heights > 25000),
    ):
        mask = coverage & segment
        result[key] = metrics(prediction[mask], selected[mask])
    return result


def common_rings(table: RadbeltAscMap, fields: list[np.ndarray], particle: str) -> np.ndarray:
    return np.logical_and.reduce(
        [locations(table, coords, particle)[2].all(axis=2) for coords in fields]
    )


def compare(tables: dict, first: np.ndarray, second: np.ndarray, fields: list[np.ndarray]) -> dict:
    maps = load_ae8_ap8_radbelt_maps()
    report = {}
    for particle in GRID:
        common = common_rings(maps[f"A{particle}8MIN"], fields, particle)
        paired = {}
        for index, state in (("I", "MIN"), ("A", "MAX")):
            key = particle + index
            model = f"A{particle}8{state}"
            mean, peak = tables[key], tables[key + "M"]
            ratio = peak[mean > 0] / mean[mean > 0]
            stats, paired[state] = assess(
                maps[model], second if model == "AP8MAX" else first, particle, mean, peak, common
            )
            report[model] = {
                "mean_peak": [key, key + "M"],
                "cells_each": mean.size,
                "positive_each": [int((v > 0).sum()) for v in (mean, peak)],
                "support_disagreements": int(((mean > 0) != (peak > 0)).sum()),
                "peak_below_mean": int((peak < mean).sum()),
                "ratio_60p5_to_61p5": int((np.abs(ratio - 61.0) < 0.5).sum()),
                **stats,
            }
        report[f"A{particle}8MIN"]["order_vs_max"] = {
            op: phase_order(low, paired["MAX"][op]) for op, low in paired["MIN"].items()
        }
    return report


def build_report(tables: dict, hashes: dict, grids: dict) -> dict:
    fields = [array for pair in grids.values() for array in pair]
    return {
        "schema": "radar.stage4.cosrad-erb.v1",
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "sha256": hashes,
        "method": "Only rings complete in every field. Legacy abs(delta)/width if upper>0.",
        "comparisons": {
            name: compare(tables, first, second, fields) for name, (first, second) in grids.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cosrad-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--nasa-year",
        type=int,
        nargs="+",
        choices=range(1945, 2021, 5),
        help="Also test NASA radbelt 0.1.8 on these epochs (offline only).",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    tables, hashes = read_reference(args.cosrad_dir)
    grids = {"historical": field_grid(None)}
    for year in sorted(set(args.nasa_year or [])):
        grids[f"NASA-IGRF-{year}"] = field_grid(year)
    write_new_json_report(args.output, build_report(tables, hashes, grids))


if __name__ == "__main__":
    main()
