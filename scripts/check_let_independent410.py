"""Audit saved CATIMA HZE fluence/flux across all Si LET channels.

Reintegrate the incident spectra. Do not call production range, transport or
LET operators. This tests the discrete model, not the physical stopping data.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import fsum
from pathlib import Path

import numpy as np

from radar.project_io import read_project_file
from radar.shielding.catima_dataset import validate_bundle_content
from radar.shielding.hze_policy import DEFAULT_CATIMA_SHA256, default_catima_path
from scripts.check_ion_balances import audit, difference, integrate, require
from scripts.run_comparison410 import DEPTHS, validate

THRESHOLDS = (1., 10.)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(6)


def al_preimages(rows, guard, depths, exit_points):
    """Invert the Al path at exit energies by quadrature and bisection."""
    al = [r for r in rows if r.material_z == 13]
    energy = np.array([r.energy_mev_per_nucleon for r in al])

    def total(r):
        return fsum((r.stopping_electronic_mev_cm2_g, r.stopping_nuclear_mev_cm2_g,
                     r.stopping_radiative_mev_cm2_g))

    # GL6 quadrature of A/S_total(E) in E. Only the segment to the right of
    # 50000 uses the guard; the electronic Si curve has no radiative step.
    left = np.array([total(guard if r.energy_mev_per_nucleon == 50000 else r) for r in al[:-1]])
    right = np.array([total(r) for r in al[1:]])
    slope = np.log(right / left) / np.diff(np.log(energy))

    def integral(idx, end):
        start = energy[idx]
        half = (end - start) / 2
        e = start[:, None] + half[:, None] * (1 + NODES)
        inv = (start[:, None] / e) ** slope[idx, None] / left[idx, None]
        return al[0].mass_parameter_u * half * (inv @ WEIGHTS)

    ranges = np.r_[0., np.cumsum(integral(np.arange(len(left)), energy[1:]))]

    def incident(exit_points):
        i = np.minimum(np.searchsorted(energy, exit_points, side="right") - 1, len(left) - 1)
        targets = ranges[i] + integral(i, exit_points) + np.asarray(depths)[:, None]
        target = np.minimum(targets.ravel(), ranges[-1])
        j = np.minimum(np.searchsorted(ranges, target, side="right") - 1, len(left) - 1)
        a, b = energy[j], energy[j + 1]
        for _ in range(50):
            mid = (a + b) / 2
            below = integral(j, mid) < target - ranges[j]
            a, b = np.where(below, mid, a), np.where(below, b, mid)
        return np.where(target == ranges[-1], energy[-1], (a + b) / 2).reshape(len(depths), -1)

    require(np.all((exit_points >= energy[0]) & (exit_points <= energy[-1])), "Al domain")
    return incident(exit_points)


def preimages(rows, guard, depths, edges, *, min_exit=None):
    """Split the energy axis at every LET crossing, then map it back through Al."""
    si = [r for r in rows if r.material_z == 14]
    energy = np.array([r.energy_mev_per_nucleon for r in si])
    # Divide by the exact integer: multiplication by rounded 0.001 can
    # put a maximum one ULP beyond the edge carrying that exact extremum.
    let = np.array([r.stopping_electronic_mev_cm2_g for r in si]) / 1000.
    require(edges[0] <= let.min() and let.max() < edges[-1], "LET domain")
    cuts = [energy[0], energy[-1]]
    for threshold in edges[1:-1]:
        ok = let >= threshold
        changes = np.flatnonzero(ok[1:] != ok[:-1])
        for i in changes:
            pair = [i, i + 1] if ok[i + 1] else [i + 1, i]
            cuts.append(np.interp(threshold, let[pair], energy[pair]))
    bounds = np.unique(cuts)
    if min_exit is not None:
        # Optional diagnostic on residual energy, never an incident cutoff.
        require(energy[0] <= min_exit < energy[-1], "residual energy limit")
        bounds = np.r_[min_exit, bounds[bounds > min_exit]]
    mid = (bounds[1:] + bounds[:-1]) / 2
    bins = np.searchsorted(edges, np.interp(mid, energy, let), side="right") - 1
    roots = al_preimages(rows, guard, depths, bounds)
    return {d: (pts, bins) for d, pts in zip(depths, roots, strict=True)}


def channel_counts(x, y, spans, size):
    """Integrate on the union of incident knots and inverse images of channel edges."""
    bounds, bins = spans
    lo, hi = max(x[0], bounds[0]), min(x[-1], bounds[-1])
    if hi <= lo:
        return np.zeros(size)
    e = np.unique(np.clip(np.concatenate((x, bounds)), lo, hi))
    values = np.interp(e, x, y)
    areas = np.diff(e) * (values[:-1] + values[1:]) / 2
    indices = np.searchsorted(bounds, e[:-1], side="right") - 1
    return np.bincount(bins[indices], weights=areas, minlength=size)


def channel_stats():
    return dict(n=0, zero=0, max_l1=0., max_relative=0.)


def check_channels(expected, actual, stats, case):
    require(np.all(np.isfinite(expected)) and np.all(expected >= 0), case)
    require(np.array_equal(expected == 0, actual == 0), f"unpaired zero: {case}")
    stats["n"] += len(actual)
    stats["zero"] += int(np.count_nonzero(actual == 0))
    if not expected.any():
        return
    change = np.abs(expected - actual)
    l1 = float(fsum(change) / fsum(expected))
    require(l1 <= 1e-10, f"Channel distribution: {case}: {l1}")
    stats["max_l1"] = max(l1, stats["max_l1"])
    mask = expected > 0
    rel = float(np.max(change[mask] / np.maximum(expected, actual)[mask]))
    stats["max_relative"] = max(rel, stats["max_relative"])


def check(project, groups, guards):
    result = project.calculation_result
    require(result is not None and not result.has_errors(), "expected current result")
    # Also require full source rosters, model-zero evidence and per-bin sums.
    summary = audit(result)
    depths = summary["depths"]
    incident, saved = {}, {}
    edges = None
    for table in result.output_tables:
        meta = dict(table.metadata)
        if meta.get("particle") != "hze":
            continue
        src, z = meta["source"], int(meta.get("species_z", 0))
        if meta["location"] == "on_orbit":
            if z in groups:
                incident[src, z] = np.asarray([row.cells for row in table.rows]).T
        elif meta.get("let_role") == "hze_species":
            depth = float(meta["shielding_areal_density_g_cm2"])
            curve = integrate(table, incident=False, let=True, peak=summary["mode"] == "peak")
            if edges is None:
                edges = curve.edges
            require(curve.edges == edges and edges[-1] == 1000., table.table_id)
            saved[src, z, depth] = np.asarray(curve.counts)

    require(project.hze_transport.dataset_sha256 == DEFAULT_CATIMA_SHA256, "CATIMA dataset")
    require(edges is not None and len(saved) == summary["active"], "missing individual spectra")
    checks = {}
    balance = channel_stats()
    for z, rows in groups.items():
        spans = preimages(rows, guards[z, 13], depths, edges)
        for src in ("gcr", "sep"):
            if (src, z) not in incident:
                continue
            x, y = incident[src, z]
            for depth, intervals in spans.items():
                key = src, z, depth
                expected = channel_counts(x, y, intervals, len(edges) - 1)
                actual = saved.pop(key)
                check_channels(expected, actual, balance, str(key))
                for threshold in THRESHOLDS:
                    start = edges.index(threshold)
                    value = fsum(expected[start:])
                    error = difference(value, fsum(actual[start:]), str(key))
                    name = f"{src}_ge_{threshold:g}"
                    row = checks.setdefault(name, dict(n=0, zero=0, max_relative=0.))
                    row["n"] += 1
                    row["zero"] += int(value == 0.)
                    if error > row["max_relative"]:
                        row.update(max_relative=error, z=z, depth=depth)
    require(not saved, "unchecked thresholds")
    return dict(**summary, thresholds=checks, channels=balance)


def check_series(folder, groups, guards):
    """Comparison exports retain inputs by Z but only the two source sums in LET."""
    edges = None
    report = dict(n=0, zero=0, max_relative=0., channels=channel_stats())
    paths = sorted(folder.glob("radar_*.json"))
    require(bool(paths), f"No comparison exports in {folder}")
    for path in paths:
        series = json.loads(path.read_bytes())["series"]
        for mode in ("peak", "fluence"):
            selected = [t for t in series if t["mode"] == mode]
            validate(selected, "peak" if mode == "peak" else "cumulative")
            for src in ("gcr", "sep"):
                tables = [t for t in selected if t["source"] == src]
                ions = [t for t in tables if t["kind"] == "ion"]
                totals = [t for t in tables if t["kind"] == "hze_let"]
                if edges is None:
                    edges = totals[0]["edges"]
                    spans = {z: preimages(rows, guards[z, 13], DEPTHS, edges)
                             for z, rows in groups.items()}
                values = {}
                for t in ions:
                    z = t["z"]
                    x, y = np.asarray(t["x"]), np.asarray(t["y"])
                    if z not in spans:
                        require(not y.any(), t["table"])
                    else:
                        values[z] = x, y
                for t in totals:
                    d = t["depth"]
                    require(t["edges"] == edges and edges[-1] == 1000., t["table"])
                    areas = np.diff(edges) * t["y"]
                    counts = np.sum([channel_counts(x, y, spans[z][d], len(areas))
                                     for z, (x, y) in values.items()], axis=0)
                    label = f"{path.name} {mode} {src} Al={d}"
                    check_channels(counts, areas, report["channels"], label)
                    for threshold in THRESHOLDS:
                        expected = fsum(counts[edges.index(threshold):])
                        actual = fsum(areas[edges.index(threshold):])
                        case = f"{label} LET>={threshold}"
                        error = difference(expected, actual, case)
                        report["n"] += 1
                        report["zero"] += int(expected == 0.)
                        if error > report["max_relative"]:
                            report.update(max_relative=error, case=case, expected=expected, actual=actual)
    return dict(exports=len(paths), **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="*", type=Path, help="Full projects with spectra by Z")
    parser.add_argument("--series", type=Path, help="Directory of radar_*.json comparison exports")
    args = parser.parse_args()
    if not args.projects and not args.series:
        parser.error("Provide projects or --series")
    payload = default_catima_path().read_bytes()
    require(sha256(payload).hexdigest() == DEFAULT_CATIMA_SHA256, "CATIMA checksum")
    groups, guards = validate_bundle_content(json.loads(payload))
    if args.series:
        print(json.dumps(check_series(args.series, groups, guards), allow_nan=False), flush=True)
    for path in args.projects:
        summary = check(read_project_file(path), groups, guards)
        print(json.dumps(dict(project=path.name, **summary), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
