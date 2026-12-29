"""Paired GCR transport: run A and B in separate interpreters, then compare.

From the same checkout of scripts, select each src directory with PYTHONPATH.
Point RADAR_CATIMA_BUNDLE and --prepared at the same local datasets.
Alternatively --populate builds reusable rows inside each new run folder.
Times cover the joint SEP/GCR source + access path and GCR only, not belts,
project I/O, snapshot checks or serialization. All ratios use A as baseline.
HZE cuts are exact, inserted before transport; proton LET remains separate.
"""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

import radar
from radar.core.project import ShieldingConfig
from radar.core.project_snapshot import calculation_config_snapshot
from radar.core.types import LetSpectrumRole, Particle, SpectrumQuantity
from radar.local_cache import local_cache
from radar.pipelines.execution import MissionRun
from radar.report_io import write_new_json_report
from radar.shielding.hze_policy import load_default_catima
from radar.shielding.mission_local import LocalMissionGL4
from radar.shielding.mission_native import LIB
from radar.spectral_balance import _curve
from radar.version import __version__
from scripts.check_ion_balances import require
from scripts.check_ions_al410 import IONS, ZERO
from scripts.check_protons_al410 import verify_components
from scripts.compare_spectra410 import store_csv
from scripts.run_comparison410 import SCENARIOS
from scripts.run_ion_let410 import PROBES, STANDARD, check_spectrum
from scripts.run_stage410 import digest, load
from scripts.stage410_plan import AL_DEPTHS, MODES, Case

TRIALS = tuple(product(("EQ1600", "EQ35786", "LEO", "HEO"), MODES))
CUTS = tuple(sorted((*STANDARD, *PROBES)))


def config(name, mode):
    if name in SCENARIOS:
        return replace(SCENARIOS[name].config(mode), shielding=ShieldingConfig(AL_DEPTHS))
    return Case(name, "8", mode, depths=AL_DEPTHS).expected()


def capture(result, mode, let_edges, fingerprint):
    """Retain native point densities on orbit and bin averages after Al."""
    data = {}

    def add(kind, z, depth, x, y):
        key = f"{kind}:{z}:{depth}"
        require(key + ":x" not in data, f"duplicate {key}")
        data[key + ":x"] = np.asarray(x)
        data[key + ":y"] = np.asarray(y)

    require(not result.calculation_result.has_errors(), "GCR failed")
    quantity = (SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if mode == "peak"
                else SpectrumQuantity.DIFFERENTIAL_FLUENCE)
    pending = IONS["gcr"] | {1}
    for item in result.on_orbit_products:
        s = item.spectrum
        if s.quantity is not quantity:
            continue
        z = 1 if s.particle is Particle.PROTON else s.species.atomic_number
        pending.remove(z)
        require(s.assessment_mode.value == mode and s.source.value == "gcr"
                and s.bin_edges is None and (z not in ZERO or not any(s.y)), f"orbit Z={z}")
        add("orbit", z, 0, s.x, s.y)
        if z == 1:
            incident = s
    require(not pending, f"missing orbital GCR species {pending}")
    for d, layer in zip(AL_DEPTHS, result.shielding_let_by_thickness, strict=True):
        require(d == layer.thickness_g_cm2, "wrong Al depth")
        (proton,) = layer.proton_by_kind.values()
        components = verify_components(incident, proton, d)
        require(any(dict(t.parameters).get("gl4_sha256") == fingerprint
                    for t in proton.secondary.transformation_chain), "missing GL4 provenance")
        for kind in ("primary", "survived", "secondary", "total"):
            add(kind, 1, d, components["edges"], components[kind])
        pending = IONS["gcr"].copy()
        for case in layer.hze_transport_result.cases:
            z = case.z
            pending.remove(z)
            if z in ZERO:
                require(case.source_zero_by_model and case.let_product is None, f"Z={z}")
                continue
            energy, si = case.energy_product.spectrum, case.let_product.spectrum
            check_spectrum(si, "gcr", mode, d, LetSpectrumRole.HZE_SPECIES, let_edges)
            require(energy.species.atomic_number == si.species.atomic_number == z, "Z mismatch")
            add("ion_energy", z, d, energy.bin_edges, energy.y)
            add("ion_let", z, d, si.bin_edges, si.y)
        require(not pending, f"missing shielded GCR species {pending}")
        (aggregate,) = layer.let_products
        si = aggregate.spectrum
        check_spectrum(si, "gcr", mode, d, LetSpectrumRole.HZE_DIRECT_ION, let_edges)
        add("hze_let", 0, d, si.bin_edges, si.y)
    depths = set(AL_DEPTHS)
    for table in result.calculation_result.output_tables:
        if table.table_id.endswith("_gcr_proton_let_behind_al"):
            d = float(dict(table.metadata)["thickness_g_cm2"])
            depths.remove(d)
            add("proton_let", 1, d, *_curve(table))
    require(not depths, f"missing proton LET {depths}")
    return data


def record(path, cfg, hze, prepared, populate):
    start = perf_counter()
    gl4 = LocalMissionGL4.for_config(cfg)
    if populate:
        gl4.prepared.directory = path.parent / "rows"
        gl4.prepared.preparing = True
    elif prepared is not None:
        gl4.prepared.directory = prepared
    bound = MissionRun(gl4).bind(cfg, hze).with_joint_access()
    built = perf_counter()
    _ = bound.joint.access
    ready = perf_counter()
    result = bound.gcr()
    stop = perf_counter()
    data = capture(result, cfg.assessment_mode.value, hze.let_edges, gl4.fingerprint)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)
    return dict(config=calculation_config_snapshot(cfg), sha256=digest(path),
                gl4=gl4.fingerprint, reused=gl4.prepared.reused, computed=gl4.prepared.computed,
                setup_s=built - start, joint_s=ready - built, gcr_s=stop - ready,
                total_s=stop - start)


def run(folder, prepared, populate=False):
    require(not (populate and prepared is not None), "cannot populate an external GL4 folder")
    if prepared is not None:
        require(prepared.is_dir(), f"missing GL4 folder: {prepared}")
    folder.mkdir()
    if populate:
        (folder / "rows").mkdir()
    hze = load_default_catima().with_let_thresholds(CUTS)
    cases = {}
    meta = dict(radar=str(Path(radar.__file__).resolve()), version=__version__, native=digest(LIB),
                catima=hze.dataset.sha256, cuts=CUTS, depths=AL_DEPTHS, cases=cases,
                populate=populate)
    print(meta, flush=True)
    with local_cache(folder / "cache"):
        for name, mode in TRIALS:
            key = f"{name}_{mode}"
            row = record(folder / f"{key}.npz", config(name, mode), hze, prepared, populate)
            cases[key] = row
            print(key, row["total_s"], row["reused"], row["computed"], flush=True)
    write_new_json_report(folder / "manifest.json", meta)


def areas(edges, density, points):
    """Piecewise linear point samples on orbit; exact bin counts after Al."""
    width = np.diff(edges)
    require(edges.ndim == density.ndim == 1 and len(width) > 0
            and len(density) == len(width) + int(points) and np.isfinite(edges).all()
            and (width > 0).all() and np.isfinite(density).all() and (density >= 0).all(),
            "invalid density or grid")
    return width * ((density[1:] + density[:-1]) / 2 if points else density)


def changes(a, b):
    return dict(area_a=a, area_b=b, delta=b - a, relative=(b - a) / a if a else None)


def measure(before, after, *, points=False, cuts=()):
    """Compare counts on A's cells, refusing shifted boundaries or extrapolation."""
    x, y = before
    u, v = after
    a = areas(x, y, points)
    finer = areas(u, v, points)
    idx = np.searchsorted(u, x)
    require(x[0] == u[0] and x[-1] == u[-1] and np.array_equal(u[idx], x),
            "candidate does not preserve baseline grid")
    b = np.add.reduceat(finer, idx[:-1])
    err = np.abs(b - a)
    i = err.argmax()
    total = a.sum()
    stats = dict(**changes(total, b.sum()), cells_a=len(a), cells_b=len(finer),
                 l1=err.sum() / total if total else None,
                 worst_share=err[i] / total if total else None, lo=x[i], hi=x[i + 1],
                 cell_a=a[i], cell_b=b[i], zeros_changed=np.count_nonzero((a == 0) != (b == 0)),
                 max_old_node_delta=np.max(np.abs(v[idx] - y)) if points else None)
    tails = []
    for cut in cuts:
        j = np.searchsorted(x, cut)
        require(j < len(a) and x[j] == cut, f"missing exact LET cut {cut}")
        change = changes(a[j:].sum(), b[j:].sum())
        tails.append(dict(cut=cut, **change, share=change["delta"] / total if total else None))
    return stats, tails


def timing(meta, suffix):
    fields = ("setup_s", "joint_s", "gcr_s", "total_s", "reused", "computed")
    # A matrix hit bypasses both computing and reading single-energy rows.
    hit = meta["reused"] == meta["computed"] == 0
    return {f"matrix_hit_{suffix}": hit, **{f"{k}_{suffix}": meta[k] for k in fields}}


def compare(baseline, candidate, folder):
    left, right = (load(p / "manifest.json") for p in (baseline, candidate))
    for field in ("catima", "native", "depths", "cuts"):
        require(left[field] == right[field], f"different {field}")
    rows, tails, times = [], [], []
    for name, mode in TRIALS:
        key = f"{name}_{mode}"
        paths = (baseline / f"{key}.npz", candidate / f"{key}.npz")
        a, b = left["cases"][key], right["cases"][key]
        require(a["config"] == b["config"], f"{key} config")
        for path, meta in zip(paths, (a, b), strict=True):
            require(digest(path) == meta["sha256"], f"{key} checksum")
        times.append(dict(case=key, **timing(a, "a"), **timing(b, "b")))
        with (np.load(paths[0], allow_pickle=False) as old,
              np.load(paths[1], allow_pickle=False) as new):
            require(set(old.files) == set(new.files) and old.files, f"{key} roster")
            for axis in sorted(f for f in old.files if f.endswith(":x")):
                kind, z, depth, _ = axis.split(":")
                labels = dict(case=key, kind=kind, z=z, depth=depth)
                y = axis[:-1] + "y"
                stats, thresholds = measure(
                    (old[axis], old[y]), (new[axis], new[y]), points=kind == "orbit",
                    cuts=left["cuts"] if kind == "hze_let" else (),
                )
                rows.append({**labels, **stats})
                tails.extend({**labels, **t} for t in thresholds)
    folder.mkdir()
    store_csv(folder / "spectra.csv", rows)
    store_csv(folder / "thresholds.csv", tails)
    store_csv(folder / "times.csv", times)
    print(f"{len(rows)} paired spectra, {len(tails)} threshold integrals, {len(times)} runs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    save = sub.add_parser("run")
    save.add_argument("folder", type=Path)
    cache = save.add_mutually_exclusive_group()
    cache.add_argument("--prepared", type=Path, help="read-only GL4 response directory")
    cache.add_argument("--populate", action="store_true", help="build GL4 rows in <folder>/rows")
    diff = sub.add_parser("compare")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("folder", type=Path)
    args = cli.parse_args()
    if args.action == "run":
        run(args.folder, args.prepared, args.populate)
    else:
        compare(args.baseline, args.candidate, args.folder)
