"""Independent E -> L channel, threshold and shape checks for step 4.10.3."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from radar.shielding.catima_dataset import validate_bundle_content
from radar.shielding.hze_policy import DEFAULT_CATIMA_SHA256, default_catima_path
from radar.version import __version__
from scripts.check_ion_balances import require
from scripts.check_ions_al410 import ACTIVE, IONS, ZERO
from scripts.check_let_independent410 import channel_counts, channel_stats, check_channels, preimages
from scripts.compare_spectra410 import store_csv
from scripts.run_ion_let410 import DEPTHS, EDGES, FINE, MID, PROBES, STANDARD
from scripts.stage410_plan import MODES, ORBITS


def inverse():
    payload = default_catima_path().read_bytes()
    require(sha256(payload).hexdigest() == DEFAULT_CATIMA_SHA256, "CATIMA checksum")
    groups, guards = validate_bundle_content(json.loads(payload))
    require(groups.keys() == ACTIVE, "CATIMA roster")
    return {z: preimages(rows, guards[z, 13], DEPTHS, FINE) for z, rows in groups.items()}


def collapse(counts, edges):
    """Sum exact subinterval areas, never interpolate the histogram centres."""
    idx = np.searchsorted(FINE, edges)
    require(np.array_equal(FINE[idx], edges) and idx[0] == 0 and idx[-1] == len(FINE) - 1,
            "non-nested grid")
    return np.add.reduceat(counts, idx[:-1], axis=-1)


def relative(a, b):
    return float(np.max(np.divide(np.abs(a - b), np.maximum(a, b),
                                  out=np.zeros_like(a), where=np.maximum(a, b) > 0)))


def metrics(areas, fine, label):
    """Distinguish a wrong native bin from sub-bin structure invisible in that bin."""
    reference = collapse(fine, EDGES)
    require(np.isfinite(areas).all() and (areas >= 0).all(), label)
    stats = channel_stats()
    check_channels(reference, areas, stats, label)
    full = areas.sum()
    if not full:
        return dict(**stats, shape=None, halves=None, worst_lo=None, worst_hi=None)
    shape = np.abs(areas / full - reference / reference.sum()).sum() / 2
    halves = collapse(fine, np.unique(np.r_[EDGES, MID])).reshape(-1, 2)
    shift = np.abs(halves[:, 0] - halves[:, 1]) / 2
    worst = shift.argmax()
    return dict(**stats, shape=shape, halves=shift.sum() / reference.sum(),
                worst_lo=EDGES[worst], worst_hi=EDGES[worst + 1])


def tails(density, fine, he, key, refined):
    for cut in (*STANDARD, *PROBES):
        exact = fine[FINE[:-1] >= cut].sum()
        helium = he[FINE[:-1] >= cut].sum()
        rerun = refined[FINE[:-1] >= cut].sum()
        require(abs(rerun - exact) <= 1e-9 * max(exact, rerun), f"{key} refined T={cut}")
        widths = np.clip(EDGES[1:] - np.maximum(EDGES[:-1], cut), 0., None)
        estimate = widths @ density
        if cut in EDGES:
            require(abs(exact - estimate) <= 1e-10 * max(exact, estimate), str((key, cut)))
        yield dict(**key, threshold=cut, on_edge=cut in EDGES, exact=exact,
                   histogram=estimate, helium=helium, refined=rerun,
                   refined_relative=(rerun - exact) / exact if exact else None,
                   relative=(estimate - exact) / exact if exact else None,
                   share_error=(estimate - exact) / fine.sum() if fine.sum() else None)


def individual(data, refined, src, mode, paths, name):
    """Compare every ion to the independent preimage integral, including zero Al."""
    key = f"{mode}_{src}"
    zs = sorted(IONS[src] - ZERO)
    spectra = data[key + "_ions"]
    require(spectra.shape == (len(DEPTHS), len(zs), len(MID)), key)
    actual = spectra * np.diff(EDGES)
    rerun = refined[key + "_ions"] * np.diff(FINE)
    require(rerun.shape == (len(DEPTHS), len(zs), len(FINE) - 1), key)
    energy = data[key + "_energy"]
    require(np.isfinite(energy).all() and (energy >= 0).all() and energy.shape == actual.shape[:2],
            f"{name} {key} energy")
    require((actual >= 0).all() and np.isfinite(actual).all(), key)
    stats = [channel_stats() for _ in DEPTHS]
    fine_stats = [channel_stats() for _ in DEPTHS]
    fine = np.zeros((len(DEPTHS), len(zs), len(FINE) - 1))
    for j, z in enumerate(zs):
        x, y = data[f"{key}_{z}"]
        require(np.array_equal([x, y], refined[f"{key}_{z}"]), f"{name} {key} Z={z} source")
        require((np.diff(x) > 0).all() and (y >= 0).all() and np.isfinite(y).all(), key)
        for i, d in enumerate(DEPTHS):
            ref = channel_counts(x, y, paths[z][d], len(FINE) - 1)
            fine[i, j] = ref
            check_channels(ref, rerun[i, j], fine_stats[i], f"{name} {key} Al={d} Z={z} refined")
            check_channels(collapse(ref, EDGES), actual[i, j], stats[i],
                           f"{name} {key} Al={d} Z={z}")
    for i, d in enumerate(DEPTHS):
        error = relative(actual[i].sum(axis=1), energy[i])
        require(error <= 1e-10, f"{name} {key} Al={d} energy balance")
        require(max(stats[i]["max_relative"], fine_stats[i]["max_relative"]) < 0.01,
                f"{name} {key} Al={d} ion channel")
        folded = collapse(rerun[i], EDGES)
        change = relative(folded, actual[i])
        require(change < 1e-9, f"{name} {key} Al={d} refinement")
        yield dict(ions=len(zs), ion_bins=stats[i]["n"], zero_bins=stats[i]["zero"],
                   fine_l1=fine_stats[i]["max_l1"], fine_relative=fine_stats[i]["max_relative"],
                   folded_relative=change,
                   ion_l1=stats[i]["max_l1"], ion_relative=stats[i]["max_relative"],
                   energy_error=error), fine[i].sum(axis=0), fine[i, zs.index(2)], actual[i].sum(axis=0)


def audit(data, refined, name, paths, summary, thresholds):
    for series, edges in ((data, EDGES), (refined, FINE)):
        require(series["orbit"] == name and series["version"] == __version__
                and series["digest"] == DEFAULT_CATIMA_SHA256
                and np.array_equal(series["edges"], edges) and np.array_equal(series["depths"], DEPTHS),
                f"{name} incompatible inputs")
    for mode in MODES:
        sources = {src: individual(data, refined, src, mode, paths, name) for src in IONS}
        curves = {src: data[f"{mode}_{src}"] for src in (*IONS, "sum")}
        rerun = {src: refined[f"{mode}_{src}"] * np.diff(FINE) for src in curves}
        for i, d in enumerate(DEPTHS):
            inputs = {src: next(rows) for src, rows in sources.items()}
            for src, density in curves.items():
                key = dict(orbit=name, mode=mode, source=src, depth=d)
                if src == "sum":
                    details = dict.fromkeys(inputs["sep"][0])
                    fine = inputs["sep"][1] + inputs["gcr"][1]
                    he = inputs["sep"][2] + inputs["gcr"][2]
                    expected = (curves["sep"][i] + curves["gcr"][i]) * np.diff(EDGES)
                else:
                    details, fine, he, expected = inputs[src]
                areas = density[i] * np.diff(EDGES)
                addition = relative(areas, expected)
                require(addition <= 1e-12, f"{key} addition")
                stats = metrics(areas, fine, str(key))
                summary.append(dict(**key, **details, **stats, addition=addition,
                                    integral=areas.sum(), peak_channel=MID[density[i].argmax()]))
                check_channels(fine, rerun[src][i], channel_stats(), f"{key} refined sum")
                thresholds.extend(tails(density[i], fine, he, key, rerun[src][i]))


def run(folder, output, orbits=ORBITS):
    paths = inverse()
    summary, thresholds = [], []
    for name in orbits:
        with (np.load(folder / f"{name}.npz", allow_pickle=False) as data,
              np.load(folder / "refined" / f"{name}.npz", allow_pickle=False) as refined):
            audit(data, refined, name, paths, summary, thresholds)
        print(name, flush=True)
    output.mkdir(exist_ok=False)
    store_csv(output / "channels.csv", summary)
    store_csv(output / "thresholds.csv", thresholds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.folder, args.output)
