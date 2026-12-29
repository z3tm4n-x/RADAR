"""4.10.2: replay all three proton paths and the two alternative item 9 sums."""

import argparse
from math import fsum
from pathlib import Path

import numpy as np

from radar.core.products import SpectrumProduct
from radar.core.types import AssessmentMode, RadiationProductKind as Kind
from radar.local_cache import local_cache
from radar.report_io import write_new_json_report
from scripts import check_belt_orbit410 as belts
from scripts.check_proton_shape410 import gcr_protons
from scripts.check_proton_union410 import solar_protons, transport, verify
from scripts.check_stage45_identity import _metadata, _zero, gcr, sep, trapped
from scripts.compare_spectra410 import store_csv
from scripts.run_stage410 import digest, load
from scripts.stage410_plan import AL_DEPTHS as AL, Case, ORBITS

OPERATORS = {"sep": sep, "gcr": gcr, "ap8": trapped, "ap9": trapped}


def sources(outputs: Path, orbit: str):
    """Use current solar and galactic protons; reuse verified orbital belt inputs."""
    folder = outputs / "validation"
    case = Case(orbit, "8", "cumulative")
    solar = solar_protons(case)
    cosmic = gcr_protons(case, include_refined=False)
    maps, _ = belts.maps_pair(folder / "map410_v6b", orbit)
    fast, _ = belts.fast_results(folder / "s410_v1", orbit)
    for mode, kind in belts.PRODUCTS.items():
        name = f"proton {kind}"
        yield (
            mode,
            {
                "sep": solar[2, Kind.PEAK_FLUX if mode == "peak" else Kind.MISSION_FLUENCE],
                "gcr": cosmic[2, Kind(kind)],
                "ap8": belts.belt_input(maps[name], "proton", kind, True),
                "ap9": belts.belt_input(fast[name], "proton", kind, False),
            },
        )


def verify_components(before, result, d):
    primary = result.primary
    if d > 0 and (not primary.bin_edges or primary.bin_edges[0] != 0.01):
        raise ValueError("Positive Al depth requires a 10 keV lower exit edge")
    kept, second, total = result.primary_survived, result.secondary, result.total
    for s in (primary, kept, second, total):
        _metadata(before, s, d)
        if (s.bin_edges, s.x, s.ordinate_basis) != (
            primary.bin_edges,
            primary.x,
            primary.ordinate_basis,
        ):
            raise ValueError("Mismatched proton components")
        if not np.isfinite(s.y).all() or min(s.y) < 0:
            raise ValueError("Invalid proton density")
    if np.any(np.asarray(kept.y) > primary.y):
        raise ValueError("Primary gained particles through nonelastic reactions")
    expected = [fsum(pair) for pair in zip(kept.y, second.y, strict=True)]
    np.testing.assert_array_equal(total.y, expected)
    return dict(
        depth=d,
        edges=total.bin_edges,
        x=total.x,
        primary=primary.y,
        survived=kept.y,
        secondary=second.y,
        total=total.y,
    )


def audit(orbit, outputs, tables, target):
    raw, sums = {}, []
    for mode, incident in sources(outputs, orbit):
        raw[mode] = {}
        for key, s in incident.items():
            _zero(s, tables)
            raw[mode][key] = dict(x=s.x, y=s.y, edges=s.bin_edges, layers=[])
        for d in AL:
            products = {}
            for key, s in incident.items():
                result = OPERATORS[key](spectrum=s, tables=tables, thickness_g_cm2=d)
                raw[mode][key]["layers"].append(verify_components(s, result, d))
                kind = (
                    Kind.MISSION_FLUENCE
                    if mode == "cumulative"
                    else (Kind.PEAK_FLUX if key == "sep" else Kind.MAXIMUM_FLUX)
                )
                products[key] = SpectrumProduct(kind, result.total)
            for belt in ("ap8", "ap9"):
                selected = [products[k] for k in ("sep", "gcr", belt)]
                stats = verify(selected, AssessmentMode(mode), d)
                stats.pop("inputs")
                sums.append(dict(orbit=orbit, mode=mode, depth=d, belt=belt, **stats))
    write_new_json_report(target / "raw" / f"{orbit}.json", raw)
    return sums


def compare_belts(outputs, tables, target, orbits):
    """Propagate only changed orbital inputs; compare on the identical exit windows."""
    folder = outputs / "validation"
    queue = folder / "s410_v1"
    for orbit in orbits:
        saved = load(target / "raw" / f"{orbit}.json")
        fast, hashes = belts.fast_results(queue, orbit)
        dense = belts.all_turns(queue, orbit, hashes, outputs)
        for key, (base, ref) in (
            ("ap8", belts.maps_pair(folder / "map410_v6b", orbit)),
            ("ap9", (fast, dense)),
        ):
            if ref is None:
                continue
            for mode, kind in belts.PRODUCTS.items():
                working = saved[mode][key]
                label = "proton " + kind
                if any(working[f] != base[label].get(f) for f in ("x", "y", "edges")):
                    raise ValueError(f"{orbit} {mode}: mismatched belt inputs")
                source = belts.belt_input(ref[label], "proton", kind, key == "ap8")
                for d, row in zip(AL, working["layers"], strict=True):
                    result = trapped(spectrum=source, tables=tables, thickness_g_cm2=d)
                    control = verify_components(source, result, d)
                    if row["depth"] != d or tuple(row["edges"]) != control["edges"]:
                        raise ValueError("Different proton exit windows")
                    stats = belts.difference(dict(row, y=row["total"]), {"y": control["total"]})
                    yield dict(orbit=orbit, mode=mode, source=key, depth=d, **stats)


def run(outputs, target, orbits, cache=None):
    folder = outputs / "validation"
    for name, pin in (("s410_v1", belts.MATRIX), ("map410_v6b", belts.MAPS)):
        if digest(folder / name / "manifest.json") != pin:
            raise ValueError(f"{name}: wrong validation matrix")
    target.mkdir(exist_ok=False)
    sums, comparisons = [], []
    with local_cache(cache or target / "cache"):
        for orbit in orbits:
            tables = transport(Case(orbit, "8", "cumulative", depths=AL))
            sums.extend(audit(orbit, outputs, tables, target))
            comparisons.extend(compare_belts(outputs, tables, target, [orbit]))
            print(orbit, len(sums), flush=True)
        store_csv(target / "sums.csv", sums)
        store_csv(target / "belt_comparison.csv", comparisons)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("outputs", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--orbit", choices=ORBITS)
    cli.add_argument("--cache", type=Path)
    args = cli.parse_args()
    run(args.outputs, args.target, [args.orbit] if args.orbit else ORBITS, args.cache)
