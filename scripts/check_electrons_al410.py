"""4.10.2: audit primary electron CSDA channels from 4.10.1 inputs only."""

import argparse
from math import fsum
from pathlib import Path

import numpy as np

from radar.erb.shielding import calculate_erb_electron_shielding_spectrum
from radar.shielding.resources import load_normative_shielding_tables
from scripts.check_belt_orbit410 import (
    MAPS,
    MATRIX,
    PRODUCTS,
    all_turns,
    belt_input,
    difference,
    fast_results,
    maps_pair,
)
from scripts.check_stage45_identity import _metadata, _zero
from scripts.compare_spectra410 import store_csv
from scripts.run_stage410 import digest
from scripts.stage410_plan import AL_DEPTHS, ORBITS


def integrate(source, cuts):
    """Split at entrance nodes; midpoint is exact for each affine or constant segment."""
    grid = np.asarray(source.bin_edges or source.x)
    y = np.asarray(source.y)
    left = np.maximum(cuts[:-1, None], grid[:-1])
    right = np.minimum(cuts[1:, None], grid[1:])
    widths = np.maximum(right - left, 0)
    if source.bin_edges is not None:
        return widths @ y
    return (widths * np.interp((left + right) / 2, grid, y)).sum(axis=1)


def check_layer(source, table, depth, out):
    """Reconstruct counts in supported parts of exit bins and the threshold ledger."""
    _metadata(source, out, depth)
    edges = np.asarray(out.bin_edges)
    x = np.asarray(table.energy_mev)
    r = np.asarray(table.range_g_cm2)
    a, *_, b = source.bin_edges or source.x
    if not (
        edges[0] == x[0] == 0.01
        and x[0] <= a < b <= x[-1]
        and edges[-1] >= b
        and r[0] < depth < r[-1]
    ):
        raise ValueError("Unexpected electron domain")
    # Keep a separate count of the 10–50 keV residuals below the AE8 entrance.
    extra = np.array([x[0], 0.05])
    mass = np.exp(np.interp(np.log(np.r_[extra, edges]), np.log(x), np.log(r))) + depth
    reverse = np.exp(np.interp(np.log(mass), np.log(r), np.log(x))).clip(a, b)
    floor, fifty = reverse[:2]
    stopped = np.clip(np.exp(np.interp(np.log(depth), np.log(r), np.log(x))), a, b)
    counts = integrate(source, np.r_[a, stopped, floor, reverse[2:]])
    actual = np.asarray(out.y) * np.diff(edges)
    expected = counts[3:]
    scale = fsum(counts)
    distance = fsum(abs(actual - expected))
    if not np.array_equal(expected == 0, actual == 0) or distance > 1e-11 * scale:
        raise ValueError("Electron channel mismatch or unpaired zero")

    m = dict(out.transformation_chain[-1].parameters)
    ledger = [
        float(m["csda_" + k])
        for k in ("stopped", "below_range_floor", "below_window", "in_window", "input")
    ]
    np.testing.assert_allclose(
        ledger, [*counts[:3], fsum(expected), scale], rtol=0, atol=1e-11 * scale
    )
    low, high = integrate(source, np.array([floor, fifty, b]))
    return dict(
        channels=len(actual),
        nonzero=np.count_nonzero(actual),
        input=scale,
        stopped=counts[0],
        below_table=counts[1],
        below_window=counts[2],
        integral=fsum(actual),
        low_10_50_kev=low,
        low_share=low / (low + high) if low + high else None,
        l1_over_input=distance / scale if scale else None,
    )


def compare(name, binned, source, ref, tables):
    model = "AE8" if binned else "AE9"
    for kind in PRODUCTS.values():
        inputs = [
            belt_input(g["electron " + kind], "electron", kind, binned)
            for g in (source, ref)
            if g is not None
        ]
        for s in inputs:
            _zero(s, tables)
        for depth in AL_DEPTHS:
            curves, metrics = [], []
            for s in inputs:
                out = calculate_erb_electron_shielding_spectrum(
                    spectrum=s,
                    tables=tables,
                    thickness_g_cm2=depth,
                ).primary
                metrics.append(check_layer(s, tables.electron_al_range, depth, out))
                curves.append(dict(x=out.x, edges=out.bin_edges, y=out.y))
            if ref is not None and curves[0]["edges"] != curves[1]["edges"]:
                raise ValueError(f"{name}: incompatible exit grids")
            delta = difference(*curves) if ref is not None else {}
            for i, metrics_row in enumerate(metrics):
                yield dict(
                    orbit=name,
                    model=model,
                    kind=kind,
                    depth=depth,
                    grid="reference" if i else "working",
                    **metrics_row,
                    **(delta if not i else {}),
                )


def campaign(outputs):
    queue = outputs / "validation" / "s410_v1"
    maps = outputs / "validation" / "map410_v6b"
    if digest(queue / "manifest.json") != MATRIX or digest(maps / "manifest.json") != MAPS:
        raise ValueError("Unexpected 4.10 series")
    tables = load_normative_shielding_tables(include_hze=False)
    for name in ORBITS:
        yield from compare(name, True, *maps_pair(maps, name), tables)
        fast, hashes = fast_results(queue, name)
        dense = all_turns(queue, name, hashes, outputs)
        yield from compare(name, False, fast, dense, tables)
        print(name, "ok", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("outputs", type=Path)
    cli.add_argument("csv", type=Path)
    args = cli.parse_args()
    store_csv(args.csv, list(campaign(args.outputs)))
