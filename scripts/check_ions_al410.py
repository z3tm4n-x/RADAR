"""4.10.2: verify current or archived ion spectra by independent Al quadrature."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from radar.shielding.catima_dataset import validate_bundle_content
from radar.shielding.hze_policy import DEFAULT_CATIMA_SHA256, default_catima_path
from scripts.check_belt_orbit410 import MATRIX
from scripts.check_ion_balances import difference, require
from scripts.check_let_independent410 import (
    al_preimages,
    channel_counts,
    channel_stats,
    check_channels,
)
from scripts.compare_spectra410 import store_csv
from scripts.run_stage410 import digest, load, receipt
from scripts.stage410_plan import AL_DEPTHS, CASES

ZERO = {84, 85, 86, 87, 88, 89, 91}
IONS = {"sep": {2, *range(6, 29)}, "gcr": set(range(2, 93))}
ACTIVE = IONS["gcr"] - ZERO


def paths(depths):
    payload = default_catima_path().read_bytes()
    require(sha256(payload).hexdigest() == DEFAULT_CATIMA_SHA256, "CATIMA checksum")
    groups, guards = validate_bundle_content(json.loads(payload))
    require(groups.keys() == ACTIVE, "CATIMA active ions")
    for z, rows in groups.items():
        edges = np.array([r.energy_mev_per_nucleon for r in rows if r.material_z == 13])
        roots = al_preimages(rows, guards[z, 13], depths, edges)
        for d, e in zip(depths, roots, strict=True):
            require(np.all(np.diff(e) >= 0) and np.all(e >= edges), f"Invalid inverse: {z}, {d}")
            yield (z, d), (edges, e)


def tables(data, case):
    result = data["calculation_result"]
    require(
        not result["has_errors"]
        and data["hze_transport"]["dataset_sha256"] == DEFAULT_CATIMA_SHA256,
        case.key,
    )
    incident, saved, losses = {}, {}, {}
    for table in result["output_tables"]:
        m = {r["key"]: r["value"] for r in table["metadata"]}
        label = table["table_id"]
        if label.endswith("_support_ledger"):
            key = label.split("_")[0], float(m["thickness_g_cm2"])
            ledger = {r["z"]: r for r in table["rows"]}
            require(
                key not in losses
                and len(ledger) == len(table["rows"])
                and ledger.keys() == IONS[key[0]],
                label,
            )
            losses[key] = ledger
        if m.get("particle") != "hze" or m.get("axis_kind") != "kinetic_energy_per_nucleon":
            continue
        src, z = m["source"], int(m["species_z"])
        unit = ("cm^-2 s^-1" if case.mode == "peak" else "cm^-2") + " (MeV/nucleon)^-1"
        require(
            z in IONS[src]
            and m["assessment_mode"] == case.mode
            and m["angular_basis"] == "omnidirectional_4pi"
            and [c["unit"] for c in table["columns"]] == ["MeV/nucleon", unit],
            label,
        )
        x, y = np.array([(r["x"], r["value"]) for r in table["rows"]]).T
        require(np.all(np.diff(x) > 0) and np.all(np.isfinite(y)) and np.all(y >= 0), label)
        if m["location"] == "on_orbit":
            require((src, z) not in incident and m["ordinate_basis"] == "point_sample", label)
            incident[src, z] = x, y
        else:
            d = float(m["shielding_areal_density_g_cm2"])
            require(
                (src, z, d) not in saved
                and m["location"] == "behind_shield"
                and m["ordinate_basis"] == "bin_average"
                and m["shielding_material"] == "Al",
                label,
            )
            saved[src, z, d] = x, y, np.array(json.loads(m["bin_edges"]))
    require(incident.keys() == {(src, z) for src, zs in IONS.items() for z in zs}, case.key)
    return incident, saved, losses


def verify(data, case, inverse):
    incident, saved, losses = tables(data, case)
    for src, zs in IONS.items():
        stats = channel_stats()
        worst = 0.0
        for d in case.depths:
            ledger = losses.pop((src, d))
            for z in zs:
                label = f"{case.key} {src} Z={z} Al={d}"
                x, y = incident[src, z]
                row = ledger[z]
                if z in ZERO:
                    require(
                        not y.any()
                        and row["input_case"] == "model_zero"
                        and row["source_integral"] == 0,
                        label,
                    )
                    continue
                require(
                    row["dataset_ref"] == f"catima-runtime:sha256:{DEFAULT_CATIMA_SHA256};Z={z}",
                    label,
                )
                edges, pre = inverse[z, d]
                u, values, bounds = saved.pop((src, z, d))
                require(
                    np.array_equal(bounds, edges)
                    and np.array_equal(u, edges[:-1] + np.diff(edges) / 2),
                    label,
                )
                require(edges[0] <= x[0] < x[-1] <= edges[-1], label)
                expected = channel_counts(x, y, (pre, np.arange(len(u))), len(u))
                actual = values * np.diff(edges)
                check_channels(expected, actual, stats, label)
                worst = max(
                    worst,
                    difference(expected.sum(), actual.sum(), label),
                    difference(expected.sum(), row["represented_integral"], label),
                )
        yield dict(
            case=case.key,
            version=data["program_version"],
            source=src,
            spectra=len(zs - ZERO) * len(case.depths),
            model_zero=len(zs & ZERO) * len(case.depths),
            max_integral=worst,
            **stats,
        )
    require(not saved and not losses, "Unexpected tables")


def audit(root, output):
    require(digest(root / "manifest.json") == MATRIX, "Unexpected campaign")
    inverse = dict(paths(sorted({d for case in CASES.values() for d in case.depths})))
    rows = []
    for key, case in CASES.items():
        info = receipt(root, key, MATRIX)
        require(info["zero_layer"]["catima"] == 108 and info["zero_layer"]["model_zero"] == 7, key)
        attempt = load(root / "done" / f"{key}.json")["attempt"]
        path = root / key / str(attempt) / "result.json"
        rows.extend(verify(load(path), case, inverse))
        print(key, max(r["max_l1"] for r in rows[-2:]), flush=True)
    store_csv(output, rows)


def orbital_ions(name):
    """The same SEP and GCR inputs for the energy and Si LET audits."""
    from radar.pipelines.execution import JointSources, build_pipeline_source_models
    from radar.pipelines.gcr import apply_ost_geomagnetic_penetration_to_gcr_products
    from radar.pipelines.sep import apply_sep_penetration
    from scripts.stage410_plan import Case

    cfg = Case(name, "8", "peak").expected()
    joint = JointSources(cfg, build_pipeline_source_models(cfg))
    return {
        "sep": apply_sep_penetration(
            penetration=joint.access.sep, products=joint.sep.products
        ).products,
        "gcr": apply_ost_geomagnetic_penetration_to_gcr_products(
            config=cfg, products=joint.gcr.products, _joint_access=joint.access
        ).products,
    }


def current(output, depths=AL_DEPTHS):
    """Run only the two ion sources and CATIMA energy operators, once per orbit."""
    from radar.shielding.hze_policy import load_default_catima
    from radar.shielding.catima_hze import transport_catima_primary
    from radar.version import __version__
    from scripts.stage410_plan import ORBITS

    inverse = dict(paths(depths))
    pairs = load_default_catima().dataset.tables_by_z
    modes = {
        "peak_differential_flux": "peak",
        "maximum_differential_flux": "peak",
        "differential_fluence": "cumulative",
    }
    rows = []
    for name in ORBITS:
        for src, items in orbital_ions(name).items():
            for mode in ("peak", "cumulative"):
                stats = channel_stats()
                worst = 0.0
                pending = IONS[src].copy()
                for product in items:
                    s = product.spectrum
                    if s.particle.value != "hze" or modes.get(s.quantity.value) != mode:
                        continue
                    z = s.species.atomic_number
                    pending.remove(z)
                    label = f"{name} {src} {mode} Z={z}"
                    require(s.assessment_mode.value == mode and s.source.value == src, label)
                    if z in ZERO:
                        require(not any(s.y), label)
                        continue
                    x, y = np.array(s.x), np.array(s.y)
                    for d in (0.0, *depths):
                        tr = transport_catima_primary(
                            s, pairs[z], d, source_mass_parameter_u=pairs[z].mass_parameter_u
                        )
                        result = tr.spectrum
                        require(result.y_unit == s.y_unit and result.quantity == s.quantity, label)
                        if not d:
                            require(
                                result.x == s.x and result.y == s.y and result.bin_edges is None,
                                label,
                            )
                            continue
                        edges, pre = inverse[z, d]
                        require(np.array_equal(result.bin_edges, edges), label)
                        expected = channel_counts(
                            x, y, (pre, np.arange(len(edges) - 1)), len(edges) - 1
                        )
                        actual = result.y * np.diff(edges)
                        check_channels(expected, actual, stats, f"{label} Al={d}")
                        worst = max(worst, difference(expected.sum(), actual.sum(), label))
                require(not pending, f"{name} {src} missing {pending}")
                rows.append(
                    dict(
                        case=f"{name}_{mode}",
                        version=__version__,
                        source=src,
                        spectra=len(IONS[src] - ZERO) * len(depths),
                        model_zero=len(IONS[src] & ZERO) * len(depths),
                        max_integral=worst,
                        **stats,
                    )
                )
        print(name, max(r["max_l1"] for r in rows[-4:]), flush=True)
    store_csv(output, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    if args.archive:
        audit(args.archive, args.output)
    else:
        current(args.output)
