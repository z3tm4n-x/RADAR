"""K46: separate incident spectrum and Al transfer effects on electron integrals.

This is a diagnostic: RADAR mission mean/day and COSRAD maximal orbital/day
are NOT the same statistic. COSRAD transfer internals are not inferred.
"""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np

from radar.core.display_units import days_for_mission_years
from radar.report_io import write_new_json_report
from radar.shielding.resources import load_normative_electron_al_range_table
from scripts.run_comparison410 import DEPTHS, SCENARIOS
from scripts.spectral_metrics410 import Curve, ratio


def area(curve, lo, hi, power=True):
    knots = curve.axis
    grid = np.r_[lo, knots[(knots > lo) & (knots < hi)], hi]
    parts, missing = curve.areas(grid, power)
    if missing.any():
        raise ValueError("Unavailable incident channels cannot be counted as zeros.")
    return float(parts.sum())


def electrons(series, run, mode, scale=1):
    result = {}
    for r in series:
        if (r["run"], r["kind"], r["source"], r["mode"]) != (run, "electron", "erb", mode):
            continue
        if r["depth"] in result or (r["depth"] is None and r.get("radbelt_unavailable_bins_zero_based")):
            raise ValueError(f"{run}: duplicate spectra or unavailable bins")
        result[r["depth"]] = Curve.read(r, scale)
    return result


def rows(run, model, reference, table):
    days = days_for_mission_years(SCENARIOS[run].years)
    radar = electrons(model, run, "fluence", 1 / days)
    cos = electrons(reference, "capture_" + run, "daily")
    cos_mean = electrons(reference, "capture_" + run, "fluence", 1 / days)[None]
    x, y = radar[None], cos[None]
    if not (x.binned and not y.binned and x.axis[-1] == 7.0 <= y.axis[-1]):
        raise ValueError(f"{run}: expected native 0.05–7 MeV RADAR bins and COSRAD points")
    hi = float(x.axis[-1])
    for lo in (0.05, 0.5):
        if lo not in x.axis:
            raise ValueError("Exact preimage audit requires a native bin boundary.")
        a, b = area(x, lo, hi), area(y, lo, hi)
        for d in sorted(k for k in cos if k is not None):
            if not np.array_equal(radar[d].axis, x.axis):
                raise ValueError("Unexpected change to native electron grid.")
            out_a, out_b = area(radar[d], lo, hi), area(cos[d], lo, hi)
            # R(E_in) = R(E_out) + d. Only retain source energies up to 7 MeV,
            # even if COSRAD reports a longer axis. Never extend the range table.
            required = table.range_at_energy(lo) + d
            incident = table.energy_at_range(required) if required <= table.max_range_g_cm2 else None
            supported = incident is not None and incident < hi
            source_a = area(x, incident, hi) if supported else 0.0
            source_b = area(y, incident, hi) if supported else 0.0
            if not isclose(out_a, source_a, rel_tol=1e-12):
                raise ValueError(f"{run}, {lo}, {d}: RADAR count mismatch")
            yield dict(
                run=run, threshold=lo, upper_mev=hi, depth=d, incident_mev=incident,
                supported_preimage=supported,
                radar_input=a, cosrad_input=b, radar_output=out_a, cosrad_output=out_b,
                input_ratio=ratio(a, b), fluence_ratio=ratio(a, area(cos_mean, lo, hi)),
                output_ratio=ratio(out_a, out_b), radar_fraction=ratio(out_a, a),
                cosrad_fraction=ratio(out_b, b),
                radar_csda=source_a, cosrad_csda=source_b,
                csda_ratio=ratio(source_a, source_b),
                radar_over_csda=ratio(out_a, source_a), cosrad_over_csda=ratio(out_b, source_b),
                cosrad_over_csda_linear=ratio(
                    area(cos[d], lo, hi, False), area(y, incident, hi, False)
                ) if supported else None,
            )


def check_native_channels(series, run, mode, table):
    """Reconstruct counts by differencing the incident integral above each threshold.

    Independent of the transport code, its bin-overlap routine and its range
    interpolator. Use only native AE8 histograms and the ESTAR table nodes.
    """
    curves = electrons(series, run, mode)
    if set(curves) != {None, *DEPTHS} or not all(c.binned for c in curves.values()):
        raise ValueError(f"{run}: expected AE8 channels at every depth")
    source = curves[None]
    energy, ranges = np.log(table.energy_mev), np.log(table.range_g_cm2)
    edges = source.axis
    if not table.energy_mev[0] <= edges[0] < edges[-1] <= table.energy_mev[-1]:
        raise ValueError("ESTAR does not cover the incident histogram")
    counts = source.y * np.diff(edges)
    above = np.r_[np.cumsum(counts[::-1])[::-1], 0.0]
    maximum = 0.0
    for depth in DEPTHS:
        dst = curves[depth]
        if not np.array_equal(dst.axis, edges):
            raise ValueError("Unexpected electron grid")
        requested = np.exp(np.interp(np.log(edges), energy, ranges)) + depth
        # Beyond the incident upper energy the represented count is zero.
        mapped = np.exp(np.interp(np.log(requested), ranges, energy, right=np.inf))
        expected = -np.diff(np.interp(mapped, edges, above))
        actual = np.diff(dst.axis) * dst.y
        distance = float(np.abs(actual - expected).sum())
        if np.any((expected == 0) != (actual == 0)) or distance > 1e-12 * above[0]:
            raise ValueError(f"{run}, {mode}, {depth}: electron channel balance failed")
        maximum = max(maximum, distance / above[0] if above[0] else 0.0)
    return dict(run=run, mode=mode, channels=len(counts) * len(DEPTHS),
                max_l1_over_incident=maximum)


def campaign(folder, *, native_only=False):
    hashes = {}

    def read(stem):
        path = folder / (stem + ".json")
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        return json.loads(raw)["series"]

    reference = None if native_only else read("cosrad")
    table = load_normative_electron_al_range_table()
    data = []
    independent = []
    for key in SCENARIOS:
        series = read("radar_" + key)
        independent.extend(check_native_channels(series, key, mode, table)
                           for mode in ("fluence", "peak"))
        if reference is not None and key.startswith("K46_"):
            data.extend(rows(key, series, reference, table))
    if native_only:
        return dict(inputs=hashes, native_balance=independent, diagnostic_only=True)
    if len(data) != 90:
        raise ValueError("Expected 5 K46 cases × 2 thresholds × 9 depths.")
    return dict(
        inputs=hashes, rows=data, native_balance=independent,
        diagnostic_only=True, energy="MeV", depth="g/cm²",
        rates="cm^-2 day^-1; RADAR mission mean vs COSRAD maximal orbital",
        transfer="Straight-ahead ESTAR Al CSDA on each incident spectrum, clipped at 7 MeV",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--native-only", action="store_true", help="Check all channels without COSRAD")
    args = cli.parse_args()
    name = "electron_balance.json" if args.native_only else "electrons.json"
    write_new_json_report(args.folder / name, campaign(args.folder, native_only=args.native_only))
