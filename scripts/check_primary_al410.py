"""Independent primary counts in the 4.10.2 proton replay; no production transport calls."""

import argparse
from math import fsum
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from radar.shielding.resources import load_normative_shielding_tables
from scripts.check_protons_al410 import AL, OPERATORS
from scripts.compare_spectra410 import store_csv
from scripts.run_stage410 import load
from scripts.stage410_plan import MODES, ORBITS

AL_ATOMS_PER_GRAM_BARN = 6.02214076e23 * 1e-24 / 26.9815385


def counts(source, cuts):
    """Split the original spectrum at incident thresholds; no cumulative cancellation."""
    binned = source["edges"] is not None
    x = np.asarray(source["edges"] if binned else source["x"])
    y = np.asarray(source["y"])
    if (
        len(x) != len(y) + int(binned)
        or not np.all(np.diff(x) > 0)
        or not np.all(np.diff(cuts) >= 0)
        or not np.all(np.isfinite(y) & (y >= 0))
    ):
        raise ValueError("Invalid input or nonmonotone mapped cuts")
    knots, to_band = np.unique(np.clip(cuts, x[0], x[-1]), return_inverse=True)
    if len(knots) < 2:
        return np.zeros(len(cuts) - 1)
    grid = np.union1d(knots, x[(x > knots[0]) & (x < knots[-1])])
    if binned:
        density = y[np.searchsorted(x, grid[:-1], side="right") - 1]
    else:
        f = np.interp(grid, x, y)
        density = (f[1:] + f[:-1]) / 2
    indices = np.searchsorted(knots, grid[:-1], side="right") - 1
    area = np.bincount(indices, density * np.diff(grid))
    result = np.zeros(len(cuts) - 1)
    result[np.diff(to_band) > 0] = area
    return result


def compare(actual, expected):
    err = np.abs(actual - expected)
    total = fsum(expected)
    if not np.all(np.isfinite(actual) & (actual >= 0)) or not np.array_equal(
        actual == 0, expected == 0
    ):
        raise ValueError("Invalid ordinate or unpaired zero")
    if fsum(err) > 1e-10 * total:
        raise ValueError("Mismatch in primary channel areas")
    if not total:
        return None, None
    return fsum(err) / total, float(np.max(err / np.where(expected > 0, expected, np.inf)))


def project(source, d, edges, centers, tables):
    """Map boundaries back to the entrance, then attenuate only covered paths."""
    table, xs = tables.proton_al_range, tables.al27_nonelastic_xs
    if xs.mt != 3 or xs.discontinuities:
        raise ValueError("Expected continuous MT3 data")
    energy, ranges = table.energy_mev, table.range_g_cm2
    width = np.diff(edges)
    if min(width) <= 0 or edges[0] < energy[0] or edges[-1] > energy[-1]:
        raise ValueError("Unexpected proton output intervals")
    # The upper support boundary may coincide with the last reachable exit at AP9.
    domain = source["edges"] or source["x"]
    if domain[0] < energy[0] or domain[-1] > energy[-1]:
        raise ValueError("Unexpected proton input support")
    limit = np.interp(domain[-1], energy, ranges) - d
    incident = np.interp(np.interp(edges, energy, ranges) + d, ranges, energy)
    incident[edges >= np.interp(limit, ranges, energy)] = domain[-1]
    incident = np.clip(incident, domain[0], domain[-1])
    floor = np.clip(np.interp(ranges[0] + d, ranges, energy), domain[0], domain[-1])
    all_counts = counts(source, [domain[0], floor, *incident, domain[-1]])
    # Separate counts inside and above the reaction support before attenuation.
    clipped = np.minimum(incident, xs.energy_mev[-1])
    covered = counts(source, clipped)
    outside = counts(source, np.maximum(incident, xs.energy_mev[-1]))
    exit_limits = np.interp(np.interp(clipped, energy, ranges) - d, ranges, energy)
    e0 = np.clip(centers, exit_limits[:-1], exit_limits[1:])
    e1 = np.clip(
        np.interp(np.interp(e0, energy, ranges) + d, ranges, energy), clipped[:-1], clipped[1:]
    )
    nodes = np.linspace(e0, e1, 65)
    sigma = np.interp(nodes, xs.energy_mev, xs.sigma_barn, left=0.0)
    stopping = np.interp(nodes, energy, table.stopping_mev_cm2_g)
    optical = AL_ATOMS_PER_GRAM_BARN * trapezoid(sigma / stopping, nodes, axis=0)
    kept = covered * np.exp(-optical) + outside
    return all_counts, kept


def primary(source, layer, tables, union):
    d = layer["depth"]
    edges = np.asarray(layer["edges"])
    width = np.diff(edges)
    all_counts, kept = project(source, d, edges, np.asarray(layer["x"]), tables)
    primary = all_counts[2:-1]
    error, channel = compare(np.asarray(layer["primary"]) * width, primary)
    survived_error, survived_channel = compare(np.asarray(layer["survived"]) * width, kept)
    # Diagnostic only: quantify primary counts missed below this source's window
    # on intervals already present in the sum with AP9. Do not extrapolate inputs.
    prefix = union[union <= edges[0]] if union is not None else []
    extra = None
    if len(prefix) > 1:
        centers = np.sqrt(prefix[1:] * prefix[:-1])
        parts, added = project(source, d, prefix, centers, tables)
        np.testing.assert_allclose(fsum(parts[1:-1]), all_counts[1], rtol=1e-10, atol=0)
        extra = fsum(added)
    part = fsum(all_counts[1:])
    below = all_counts[1]
    total = fsum(np.asarray(layer["total"]) * width)
    second = fsum(np.asarray(layer["secondary"]) * width)
    return dict(
        depth=d,
        channels=len(primary),
        csda_error=error,
        csda_channel=channel,
        survived_error=survived_error,
        survived_channel=survived_channel,
        below=below,
        below_share=below / part if part else None,
        extra_primary_on_ap9_union=extra,
        inside=fsum(primary),
        above=all_counts[-1],
        survived=fsum(kept),
        secondary=second,
        total=total,
        secondary_share=second / total if total else None,
    )


def audit(raw, output, orbits=ORBITS):
    tables = load_normative_shielding_tables(include_hze=False)
    rows = []
    for name in orbits:
        report = load(raw / f"{name}.json")
        for mode in MODES:
            spectra = report[mode]
            unions = [
                np.unique(
                    np.concatenate(
                        [spectra[k]["layers"][i]["edges"] for k in ("sep", "gcr", "ap9")]
                    )
                )
                for i in range(len(AL))
            ]
            for model in OPERATORS:
                source = spectra[model]
                if tuple(r["depth"] for r in source["layers"]) != AL:
                    raise ValueError(f"{name}: wrong thicknesses")
                for layer, union in zip(source["layers"], unions, strict=True):
                    result = primary(
                        source, layer, tables, union if model in ("sep", "gcr") else None
                    )
                    rows.append(dict(orbit=name, mode=mode, source=model, **result))
    store_csv(output, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    audit(args.raw, args.output)
