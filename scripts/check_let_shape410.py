"""High-LET shape on common intervals, and per-Z replay of archived orbital inputs.

No fit to COSRAD. Use exactly the archived time statistic for replay. A
daily maximum divided by seconds/day is not a RADAR channel maximum.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from radar.core.display_units import SECONDS_PER_DAY
from radar.shielding.catima_dataset import validate_bundle_content
from radar.shielding.hze_policy import DEFAULT_CATIMA_SHA256, default_catima_path
from scripts.check_ion_balances import require
from scripts.check_let_independent410 import preimages
from scripts.compare_spectra410 import EXTRA, proposals, store_csv
from scripts.run_comparison410 import SCENARIOS, validate
from scripts.spectral_metrics410 import Curve, ratio

# Common printed knots, ending at L.3.1.4 for SEP and L.3.2.4 for GCR.
KNOTS = [1., 1.26, 1.58, 2., 2.51, 3.16, 3.98, 5.01, 6.31, 7.94, 10.,
         12.6, 15.8, 20., 25.1, 31.6, 39.8, 50.1, 63.1, 79.4, 100., 126.]
EDGES = {"sep": np.array(KNOTS[:17]), "gcr": np.array(KNOTS)}
DEPTHS = (.01, .0316, .1, .316, 1., 3., 10., 31.6, 100.)


def areas(curve, edges, power=True):
    """Integrate without extrapolation, preserving each histogram boundary."""
    grid = np.union1d(curve.axis, edges)
    grid = grid[(grid >= edges[0]) & (grid <= edges[-1])]
    values, gaps = curve.areas(grid, power)
    require(not gaps.any(), "missing LET channel")
    return np.add.reduceat(values, np.searchsorted(grid, edges[:-1]))


def distance(a, b):
    """Total variation on probability masses, undefined for an empty spectrum."""
    if not a.sum() or not b.sum():
        return None
    return float(np.abs(a / a.sum() - b / b.sum()).sum() / 2)


def replay(curve, spans, limit, n, power):
    """Integrate the *incident* curve over all Al/Si preimages of each bin."""
    cuts, bins = spans
    lo = max(cuts[0], curve.axis[0])
    hi = min(cuts[-1], curve.axis[-1], limit)
    if lo >= hi:
        return np.zeros(n)
    grid = np.unique(np.clip(np.concatenate((cuts, curve.axis)), lo, hi))
    counts, gaps = curve.areas(grid, power)
    require(not gaps.any(), "missing input energy channel")
    idx = np.searchsorted(cuts, grid[:-1], side="right") - 1
    return np.bincount(bins[idx], weights=counts, minlength=n)


def orbit(rows, src, mode, archive=False):
    selected = [r for r in rows if r["source"] == src and r["kind"] == "ion"
                and r["mode"] == mode and r["depth"] is None]
    expected = set(range(2, 93 if src == "gcr" else 29))
    if src == "sep" and not archive:
        expected -= {3, 4, 5}
    require(sorted(r["z"] for r in selected) == sorted(expected), "orbital roster")
    if archive:
        time = {"daily": "*day", "peak": "*s", "fluence": ""}[mode]
        require(all(r["y_unit"] == f"1/((MeV/nucleon)*cm2{time})" for r in selected), "units")
    scale = 1 / SECONDS_PER_DAY if mode == "daily" else 1.
    result = {r["z"]: Curve.read(r, scale) for r in selected}
    require(all(c.axis[0] == 1 and not c.binned for c in result.values()), "orbital grids")
    if src == "sep" and archive:
        for z in (3, 4, 5):
            require(not result.pop(z).y.any(), "unexpected nonzero SEP Li/Be/B")
    return result


def energy_shape(model, reference):
    """Same time basis. Compare probability masses between printed energy knots."""
    lo, hi = max(model.axis[0], reference.axis[0]), min(model.axis[-1], reference.axis[-1])
    require(lo < hi, "no common energy interval")
    edges = np.unique(np.clip(reference.axis, lo, hi))
    a = areas(model, edges, False)  # linear incident spectra in RADAR transport
    b = areas(reference, edges)
    return dict(lo=lo, hi=hi, radar=a.sum(), archive=b.sum(), ratio=ratio(a.sum(), b.sum()),
                distance=distance(a, b), distance_linear=distance(a, areas(reference, edges, False)))


def summarize(case, edges, curves, summary, channels):
    ref = curves["reference"]
    for name, a in curves.items():
        total = a.sum()
        require(np.all(np.isfinite(a)) and np.all(a >= 0), name)
        summary.append(dict(**case, model=name, integral=total, ratio=ratio(total, ref.sum()),
                            distance=distance(a, ref), below_1_58=ratio(a[:2].sum(), total),
                            distance_from_1_58=distance(a[2:], ref[2:]),
                            above_10=ratio(a[10:].sum(), total),
                            ratio_above_10=ratio(a[10:].sum(), ref[10:].sum())))
        for lo, hi, value in zip(edges[:-1], edges[1:], a, strict=True):
            channels.append(dict(**case, model=name, lo=lo, hi=hi, integral=value,
                                 density=value / (hi - lo), fraction=ratio(value, total)))


def parts(src, rows, ref, spans, native, ions, case):
    """Compare native inputs and a change of input only at the same Al and LET bins."""
    d = ref["depth"]
    radar, matched, peak = rows
    edges = EDGES[src]
    totals = {}
    n = len(native) - 1
    for z, base in radar.items():
        if z not in spans:
            require(not (base.y.any() or matched[z].y.any() or peak[z].y.any()), "missing CATIMA ion")
            continue
        normal, clipped = spans[z]
        limit = min(base.axis[-1], matched[z].axis[-1], peak[z].axis[-1])
        options = {
            "radar_full": (base, normal, False, base.axis[-1]),
            "radar_common": (base, normal, False, limit),
            "cos_input": (matched[z], normal, True, limit),
            "cos_linear": (matched[z], normal, False, limit),
            "cos_peak": (peak[z], normal, True, limit),
            "cos_exit_1": (matched[z], clipped, True, limit),
        }
        for name, (curve, mapping, power, hi) in options.items():
            counts = replay(curve, mapping[d], hi, n, power)
            spec = Curve(native, counts / np.diff(native), True, np.zeros(n, bool))
            a = areas(spec, edges)
            if name not in totals:
                totals[name] = np.zeros_like(a)
            totals[name] += a
            if name in ("radar_full", "cos_input", "cos_peak"):
                ions.append(dict(**case, model=name, z=z, low=a[:2].sum(),
                                 middle=a[2:10].sum(), high=a[10:].sum(), total=a.sum()))
    return totals


def campaign(folder, output):
    hashes = {}

    def read(stem):
        raw = (folder / (stem + ".json")).read_bytes()
        hashes[stem] = sha256(raw).hexdigest()
        return json.loads(raw)

    refs = read("cosrad")["series"]
    ost = read("ost")["series"]
    payload = default_catima_path().read_bytes()
    require(sha256(payload).hexdigest() == DEFAULT_CATIMA_SHA256, "CATIMA checksum")
    groups, guards = validate_bundle_content(json.loads(payload))
    summary, channels, ions, energy = [], [], [], []
    archived = [r for r in refs if r["kind"] == "hze_let"]
    require(len(archived) == 109, "expected seven archived runs")
    by_run = {}
    for r in archived:
        name = r["run"]
        run = EXTRA.get(name, name.removeprefix("capture_"))
        by_run.setdefault(run, []).append(r)
    expected = {(run, src, d) for run in SCENARIOS if run.startswith("K46_") or run == "EQ1600"
                for src in EDGES for d in DEPTHS} | {("EQ35786", "gcr", .01)}
    require({(run, r["source"], r["depth"]) for run, batch in by_run.items()
             for r in batch} == expected, "wrong archive coverage")

    he_si = [r for r in groups[2] if r.material_z == 14]
    peak = max(he_si, key=lambda r: r.stopping_electronic_mev_cm2_g)
    require(1 < peak.stopping_electronic_mev_cm2_g / 1000 < 1.58, "He LET maximum")
    bounds = preimages(groups[2], guards[2, 13], (0., *DEPTHS), [0., 1., 1.58, 1000.])
    window = []
    for depth, (x, bins) in bounds.items():
        require(bins.tolist() == [0, 1, 0], "expected one He interval")
        window.append(dict(depth=depth, lo_mev_u=x[1], hi_mev_u=x[2],
                           max_let=peak.stopping_electronic_mev_cm2_g / 1000,
                           at_mev_u=peak.energy_mev_per_nucleon))

    native = None
    for run, scenario in SCENARIOS.items():
        data = read("radar_" + run)
        require(data["scenario"] == vars(scenario), run)
        tables = data["series"]
        for mode in ("peak", "fluence"):
            validate([t for t in tables if t["mode"] == mode], "cumulative" if mode == "fluence" else mode)
        saved = {(r["source"], r["mode"], r["depth"]): r for r in tables if r["kind"] == "hze_let"}
        require(all(r["edges"][-1] < 1. for r in tables if r["kind"] == "proton_let"),
                "proton LET overlaps analysis window")
        if native is None:
            native = np.array(next(iter(saved.values()))["edges"])
            spans = {z: (preimages(rows, guards[z, 13], DEPTHS, native),
                         preimages(rows, guards[z, 13], DEPTHS, native, min_exit=1.))
                     for z, rows in groups.items()}
        require(all(np.array_equal(t["edges"], native) for t in saved.values()), "different LET binning")

        inputs = {}
        for ref in by_run.get(run, []):
            src, d, mode = ref["source"], ref["depth"], ref["mode"]
            edges = EDGES[src]
            require(mode == ("peak" if run == "EQ35786" else "daily"), "wrong time basis")
            time = "day" if mode == "daily" else "s"
            require(ref["y_unit"] == f"1/((MeV cm2/mg)*cm2*{time})", "LET units")
            case = dict(run=run, source=src, depth=d, ref=ref["file"], mode=mode)
            if src not in inputs:
                capture = [r for r in refs if r["run"] == ref["run"]]
                inputs[src] = (orbit(tables, src, "peak"), orbit(capture, src, mode, True),
                               orbit(capture, src, "peak", True))
                for statistic in ("peak", "fluence"):
                    model = orbit(tables, src, statistic)
                    other = orbit(capture, src, statistic, True)
                    for z, curve in model.items():
                        energy.append(dict(run=run, source=src, mode=statistic, z=z,
                                           **energy_shape(curve, other[z])))
            actual = Curve.read(ref, 1 / SECONDS_PER_DAY if mode == "daily" else 1.)
            curves = dict(reference=areas(actual, edges), ref_linear=areas(actual, edges, False),
                          radar=areas(Curve.read(saved[src, "peak", d]), edges))
            rerun = parts(src, inputs[src], ref, spans, native, ions, case)
            check = rerun.pop("radar_full")
            require(np.abs(check - curves["radar"]).sum() <= 1e-9 * curves["radar"].sum(),
                    f"failed to recover the original high-LET bands: {case}")
            summarize(case, edges, {**curves, **rerun}, summary, channels)

        for ref in ost:
            if ref["kind"] != "hze_let":
                continue
            for target, mode, _, scale, _ in proposals(ref):
                if target != run:
                    continue
                src, d = ref["source"], ref["depth"]
                edges = EDGES[src]
                actual = Curve.read(ref)
                case = dict(run=run, source=src, depth=d, ref=ref["id"], mode=ref["mode"])
                curves = dict(reference=areas(actual, edges), ref_linear=areas(actual, edges, False),
                              radar=areas(Curve.read(saved[src, mode, d], scale), edges))
                summarize(case, edges, curves, summary, channels)

    require(len(summary) == 109 * 8 + 144 * 3, "unexpected comparison count")
    require(len(energy) == 2 * (7 * 91 + 6 * 24), "unexpected orbital comparison count")
    output.mkdir(parents=True, exist_ok=False)
    for name, result in (("summary", summary), ("channels", channels), ("ions", ions),
                         ("helium_window", window), ("energy", energy)):
        store_csv(output / (name + ".csv"), result)
        print(name, len(result))
    store_csv(output / "inputs.csv", [dict(name=k, sha256=v) for k, v in
                                      dict(hashes, CATIMA=DEFAULT_CATIMA_SHA256).items()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    campaign(args.folder, args.output)
