"""Blind test of TRARA2 ray geometry on Appendix A, never a production lookup.

The stored AE8/AP8 quantity and contour spacing are not those of Appendix A.
Keep the printed knots, adapt only the two-shell geometry, and retain NaNs
for missing support. No parent fluxes are used to predict any held-out row.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from radar.core.spectrum_ops import integrate_differential_spectrum_finite_upper_bound
from radar.erb.field import ost_l_shell_b_over_b0
from radar.erb.model import OstErbModel
from radar.erb.ost_tables import OstErbFluxTable, OstErbShell, load_ost_erb_appendix_a_tables
from radar.erb.radbelt import RadbeltAscMap
from radar.erb.resources import load_ae8_ap8_radbelt_maps
from radar.erb.trajectory import sample_erb_trajectory
from radar.validation.report_io import write_new_json_report
from scripts.check_erb_boundaries import _gap_labels
from scripts.check_erb_edge_interpolation import predict
from scripts.check_erb_sampling import SCENARIOS, Record

# Fixed in cm^-2 s^-1 MeV^-1 before holding out any data. Not fitted to a row.
SCALES = (1.0, 0.01)


class AmbiguousRay(ValueError):
    """Some rays have no unique intersection with a printed contour."""


def _ray_profile(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The first zero ends the positive curve. Do not repair ambiguous crossings."""
    if len(x) < 2 or x[0] != 0 or np.any(np.diff(x) <= 0):
        raise ValueError("Expected increasing B/B0 starting at 1.")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Invalid contour coordinates.")
    if np.any((y[:-1] == 0) & (y[1:] > 0)):
        raise ValueError("A positive profile cannot restart after reaching zero.")
    stop = min(len(x), np.count_nonzero(y) + 1)
    slopes = y[1:stop] / x[1:stop]
    if np.any(np.diff(slopes) >= 0):
        raise AmbiguousRay("A ray intersects the contour more than once.")
    return x[:stop], y[:stop], slopes


def _intersection(profile: tuple[np.ndarray, ...], rays: np.ndarray) -> np.ndarray:
    """Intersect y = slope*x with each segment of a piecewise-linear profile."""
    x, y, slopes = profile
    if not len(slopes):  # identically zero side: apex, as in TRARA2 label 35
        return np.zeros_like(rays)
    i = np.searchsorted(-slopes, -rays)
    if np.any(i >= len(slopes)):
        raise ValueError("Extrapolation beyond the final printed segment.")
    dx = x[i + 1] - x[i]
    dy = y[i + 1] - y[i]
    crossing = (y[i] * dx - x[i] * dy) / (rays * dx - dy)
    # A knot on the limiting ray belongs to the domain even if recomputing
    # its intersection would shift it inward by one floating-point step.
    return np.where(rays == slopes[i], x[i + 1], crossing)


def contour(
    x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray, weight: float, query: np.ndarray
) -> np.ndarray:
    """Blend knots on common rays in (B/B0 - 1, transformed ordinate) space."""
    if not 0 < weight < 1:
        raise ValueError("Held-out L must lie between the two remaining shells.")
    left, right = _ray_profile(x0, y0), _ray_profile(x1, y1)
    a, b = left[2], right[2]
    minimum = max(a[-1] if len(a) else 0.0, b[-1] if len(b) else 0.0)
    rays = np.union1d(a, b)[::-1]
    rays = rays[rays >= minimum]
    x = (1 - weight) * _intersection(left, rays) + weight * _intersection(right, rays)
    y = np.r_[(1 - weight) * y0[0] + weight * y1[0], x * rays]
    x = np.r_[0.0, x]
    # Extend a shared printed zero plateau only within the endpoint chord.
    end = (1 - weight) * x0[-1] + weight * x1[-1]
    if y0[-1] == y1[-1] == 0 and end > x[-1]:
        x, y = np.r_[x, end], np.r_[y, 0.0]
    if np.any(np.diff(x) <= 0) or not np.isfinite(x).all():
        raise ValueError("Invalid merged contour.")
    return np.asarray(np.interp(query, x, y, left=np.nan, right=np.nan))


def _prefix(row: tuple[int, ...], step: float) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the strictly advancing, positive part of one native map contour."""
    y = row[2] - np.arange(len(row) - 2) * step
    end = next((i for i in range(1, len(y)) if row[i + 2] <= 0 or y[i] <= 0), len(y))
    return np.cumsum([0.0, *row[3 : end + 2]]), y[:end]


def native_control(native: RadbeltAscMap) -> Record:
    """Compare with RADAR's TRARA2 on original map rows, not on Appendix A."""
    data = native.map_values
    errors = []
    start = 0
    while data[start] > 0:
        end = start + data[start]
        j = start + 2
        while j < end:
            p = data[j : j + data[j]]
            if len(p) < 3 or j + len(p) > end:
                raise ValueError("Invalid native L record.")
            j += len(p)
            if j == end:
                break
            q = data[j : j + data[j]]
            if min(len(p), len(q)) < 6 or q[1] - p[1] < 2:
                continue
            x0, y0 = _prefix(p, native.fistep)
            x1, y1 = _prefix(q, native.fistep)
            if min(len(x0), len(x1)) < 2:
                continue
            il = (p[1] + q[1]) // 2
            ib = np.unique(np.linspace(0, max(x0[-1], x1[-1]), 8).astype(int))
            y = contour(x0, y0, x1, y1, (il - p[1]) / (q[1] - p[1]), ib)
            for v, b in zip(y, ib, strict=True):
                if np.isfinite(v):
                    ref = native.trara2_scaled_log_integral(start=start + 3, il=il, ib=int(b))
                    errors.append(float(abs(v - ref) / native.descriptor[6]))
        start = end
    if not errors or not np.isfinite(errors).all():
        raise ValueError("No valid native comparison.")
    return {"points": len(errors), "max_abs_log10_error": max(errors)}


def transfer(
    left: OstErbShell, right: OstErbShell, level: float, ratios: np.ndarray, scale: float | None
) -> np.ndarray:
    """Interpolate independently at each energy. The withheld shell is not an input."""
    if left.l_shell >= right.l_shell or (
        scale is not None and (not np.isfinite(scale) or scale <= 0)
    ):
        raise ValueError("Invalid scale or L interval.")
    if ratios.ndim != 1 or not np.isfinite(ratios).all() or np.any(ratios < 1):
        raise ValueError("Invalid B/B0.")
    weight = (level - left.l_shell) / (right.l_shell - left.l_shell)
    x0, x1 = (np.asarray(s.b_over_b0) - 1 for s in (left, right))
    if scale is None:
        # Native log floor applied only to integrated data, never the default.
        y0, y1 = (np.log(np.maximum(s.flux, 1.0)) for s in (left, right))
    else:
        y0, y1 = (np.log1p(np.asarray(s.flux) / scale) for s in (left, right))
    result = np.full((len(ratios), y0.shape[1]), np.nan)
    for j, (a, b) in enumerate(zip(y0.T, y1.T, strict=True)):
        try:
            result[:, j] = contour(x0, a, x1, b, weight, ratios - 1)
        except AmbiguousRay:
            # Do not silently sort, smooth or choose a crossing for this threshold.
            continue
    with np.errstate(invalid="ignore", over="raise"):
        if scale is None:
            return np.where(result == 0, 0.0, np.exp(result))
        return np.asarray(scale * np.expm1(result))


def gap_coverage(table: OstErbFluxTable, coords: np.ndarray) -> dict[str, int]:
    """Count geometrically estimable gaps only. Never return substitute fluxes."""
    if (
        coords.ndim != 2
        or coords.shape[1] != 2
        or not np.isfinite(coords).all()
        or np.any(coords[:, 0] <= 0)
        or np.any(coords[:, 1] < 1)
    ):
        raise ValueError("Expected finite, valid magnetic coordinates.")
    labels, _ = _gap_labels(table, coords)
    missing = ~np.char.startswith(labels, "covered")
    inside = coords[np.char.startswith(labels, "inside_strip")]
    counts = np.zeros(len(inside), dtype=int)
    for j, (level, ratio) in enumerate(inside):
        i = int(np.searchsorted(table.l_grid, level))
        if table.l_grid[i] == level:
            continue
        vector = transfer(table.shells[i - 1], table.shells[i], level, np.array([ratio]), 1.0)
        counts[j] = np.isfinite(vector).sum()
    full = counts == len(table.energies_mev)
    return {
        "visits": len(coords),
        "missing": int(missing.sum()),
        "inside": len(inside),
        "partial": int(np.count_nonzero((counts > 0) & ~full)),
        "whole": int(full.sum()),
    }


def _integrals(
    rows: np.ndarray, energies: tuple[float, ...], *, linear: bool = False
) -> np.ndarray:
    """Finite integral above each threshold except the identically zero final one."""
    if linear:
        areas = (rows[:, 1:] + rows[:, :-1]) * 0.5 * np.diff(energies)
        return np.cumsum(areas[:, ::-1], axis=1)[:, ::-1]
    return np.array(
        [
            integrate_differential_spectrum_finite_upper_bound(
                energies=energies,
                differential_values=row,
                upper_energy_bound=energies[-1],
            )[:-1]
            for row in rows
        ]
    ).reshape(-1, len(energies) - 1)


def _compare(
    reference: np.ndarray,
    estimate: np.ndarray,
    mask: np.ndarray,
    energies: tuple[float, ...],
    *,
    integral: bool = False,
) -> Record:
    """Match cells for node errors, entire rows for integrated spectra."""
    if not np.isfinite(estimate[mask]).all() or np.any(estimate[mask] < 0):
        raise ValueError("Invalid value on the comparison set.")
    absolute = np.where(mask, np.abs(estimate - reference), 0.0).sum(axis=0)
    mass = np.where(mask, reference, 0.0).sum(axis=0)
    errors = [float(a / b * 100) if b else None for a, b in zip(absolute, mass, strict=True)]
    finite = [v for v in errors if v is not None]
    whole = mask.all(axis=1)
    if integral:
        obs, pred = reference[whole, 0], estimate[whole, 0]
    else:
        obs = _integrals(reference[whole], energies)[:, 0]
        pred = _integrals(estimate[whole], energies)[:, 0]
    return {
        "cells": int(mask.sum()),
        "by_energy": mask.sum(axis=0).tolist(),
        "positive_cells": int(np.count_nonzero(mask & (reference > 0))),
        "false_positives": int(np.count_nonzero(mask & (reference == 0) & (estimate > 0))),
        "missed_positives": int(np.count_nonzero(mask & (reference > 0) & (estimate == 0))),
        "l1_pct_by_energy": errors,
        "median_l1_pct": float(np.median(finite)) if finite else None,
        "whole_rows": int(whole.sum()),
        "band_l1_pct": (float(np.abs(pred - obs).sum() / obs.sum() * 100) if obs.sum() else None),
    }


def _holdout(table: OstErbFluxTable, i: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    shells = table.shells
    left, held, right = shells[i - 1 : i + 2]
    reduced = replace(table, shells=shells[:i] + shells[i + 1 :])
    ratios = np.array(held.b_over_b0)
    positions = np.column_stack((np.full(len(ratios), held.l_shell), ratios))
    values = {}
    for angular, name in ((False, "raw"), (True, "angular")):
        ok, _, estimates = predict(left, right, positions, angular=angular)
        grid = np.full((len(ratios), len(table.energies_mev)), np.nan)
        grid[ok] = estimates
        values[name] = grid
    for scale in SCALES:
        values[f"ray_{scale:g}"] = transfer(left, right, held.l_shell, ratios, scale)

    def integrated(s: OstErbShell, linear: bool) -> OstErbShell:
        bands = _integrals(np.asarray(s.flux), table.energies_mev, linear=linear)
        return replace(s, flux=tuple(map(tuple, bands)))

    for rule in ("power", "linear"):
        lo, hi = (integrated(s, rule == "linear") for s in (left, right))
        values[rule + "_floor"] = transfer(lo, hi, held.l_shell, ratios, None)
        values[rule + "_log1p"] = transfer(lo, hi, held.l_shell, ratios, 1.0)
    local = np.full_like(values["raw"], np.nan)
    for j, ratio in enumerate(held.b_over_b0):
        vector = reduced.bounded_vector(l_shell=held.l_shell, b_over_b0=ratio)
        if vector is not None:
            local[j] = vector
    values["ost"] = local
    return np.asarray(held.flux), values


def _band_scores(
    target: np.ndarray, estimates: dict[str, np.ndarray], energies: tuple[float, ...]
) -> Record:
    common = np.logical_and.reduce([np.isfinite(v) for v in estimates.values()])
    return {
        "available": {
            k: _compare(target, v, np.isfinite(v), energies, integral=True)
            for k, v in estimates.items()
        },
        "paired": {
            k: _compare(target, v, common, energies, integral=True) for k, v in estimates.items()
        },
        "nonmonotone_rows": {
            k: int(np.count_nonzero(np.any(np.diff(v, axis=1) > 0, axis=1)))
            for k, v in estimates.items()
        },
    }


def challenge(table: OstErbFluxTable) -> Record:
    trials = [_holdout(table, i) for i in range(1, len(table.shells) - 1)]
    truth = np.vstack([rows for rows, _ in trials])
    methods = {key: np.vstack([pred[key] for _, pred in trials]) for key in trials[0][1]}
    complete = np.isfinite(methods["ray_1"]).all(axis=1)
    bands = {}
    for rule in ("power", "linear"):
        estimates = {k: methods.pop(rule + "_" + k) for k in ("floor", "log1p")}
        after = np.full_like(estimates["floor"], np.nan)
        after[complete] = _integrals(
            methods["ray_1"][complete], table.energies_mev, linear=rule == "linear"
        )
        bands[rule] = {**estimates, "after_ray": after}
    full = np.isfinite(methods["ost"]).all(axis=1)
    result = {"energies_mev": table.energies_mev, "held_rows": len(truth)}
    for label, rows in (("gaps", ~full), ("interior", full)):
        ref = truth[rows]
        predictions = {k: v[rows] for k, v in methods.items() if k != "ost" or label == "interior"}
        coverage = {k: np.isfinite(v) for k, v in predictions.items()}
        paired = np.logical_and.reduce(list(coverage.values()))
        result[label] = {
            "rows": len(ref),
            "positive_cells": int(np.count_nonzero(ref)),
            "available": {
                k: _compare(ref, v, coverage[k], table.energies_mev) for k, v in predictions.items()
            },
            "paired": {
                k: _compare(ref, v, paired, table.energies_mev) for k, v in predictions.items()
            },
            "integrals": {
                rule: _band_scores(
                    _integrals(ref, table.energies_mev, linear=rule == "linear"),
                    {k: v[rows] for k, v in sub.items()},
                    table.energies_mev,
                )
                for rule, sub in bands.items()
            },
        }
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orbit", choices=SCENARIOS)
    parser.add_argument("--steps", type=int, help="steps per orbit for an optional coverage test")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    if bool(args.orbit) != (args.steps is not None) or (args.orbit and args.steps < 2):
        parser.error("Supply --orbit and --steps >= 2 together.")
    tables = load_ost_erb_appendix_a_tables().tables
    report: Record = {
        "schema": "radar.stage4.erb_trara_transfer.v1",
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "scope": "Blind Appendix A recovery, not an orbit error or replacement flux.",
        "metric": "100 sum(abs(prediction - reference)) / sum(reference) per energy; "
        "null for zero denominator. Paired = common finite cells in this group.",
        "rays": "ln(1+flux/q), q in cm^-2 s^-1 MeV^-1. No extrapolation.",
        "integrals": "From each energy except the last to Emax in cm^-2 s^-1. "
        "floor: log clipped at zero, decoded to zero there; log1p: q=1; "
        "after_ray: integrate a complete differential ray_1 prediction.",
        "native_control": {n: native_control(m) for n, m in load_ae8_ap8_radbelt_maps().items()},
        "tables": {t.name: challenge(t) for t in tables},
    }
    if args.orbit:
        track = sample_erb_trajectory(
            SCENARIOS[args.orbit].orbit, steps_per_orbit=args.steps, initial_longitude_deg=0
        )
        coefficients = OstErbModel()._igrf_coefficients()
        fields = [ost_l_shell_b_over_b0(p, coefficients=coefficients) for p in track]
        x = np.array([(p.l_shell, p.b_over_b0) for p in fields if p.valid]).reshape(-1, 2)
        report["coverage"] = {
            "orbit": args.orbit,
            "steps_per_orbit": args.steps,
            "initial_longitude_deg": 0,
            "failed_traces": len(fields) - len(x),
            "method": "ray_1",
            "tables": {t.name: gap_coverage(t, x) for t in tables},
        }
    write_new_json_report(args.output, report)


if __name__ == "__main__":
    main()
