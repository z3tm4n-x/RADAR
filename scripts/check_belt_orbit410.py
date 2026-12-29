"""4.10.1: verify orbit-only belt spectra. Reads completed receipts, never resumes a run."""

import argparse
from math import fsum, isclose
from pathlib import Path

import numpy as np

from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationProductKind, SpectrumCompleteness, SpectrumQuantity
from radar.core.units import Unit
from radar.erb import irene, mcilwain
from radar.erb.model import AE8_AP8_MAP_DATASET_REFS, ERB_WOLF_DATASET_REF, _erb_spectrum
from scripts.compare_spectra410 import store_csv
from scripts.run_stage410 import digest, load, receipt
from scripts.stage410_plan import CALIBRATION, ORBITS
from scripts.stage45_erb_inputs import AP9_INDEX, PRODUCTS, _irene, _read

MATRIX = "a777149b4c695466011d5c27e9ee4598f23fcbc7bdf752c091df8937c7b8e3ab"
MAPS = "b0a604b2a2bc738cc38feff069c29a29f2e0209c383f35c003649cc2e90f0b57"
SECONDS = 5 * 31557600
AXES = {
    "proton": (irene.AP9_MEV, irene.AP9_KNOTS_MEV, mcilwain._PROTON_EDGES),
    "electron": (irene.AE9_MEV, irene.AE9_KNOTS_MEV, mcilwain._ELECTRON_EDGES),
}
UNITS = {"maximum_flux": "cm^-2 s^-1 MeV^-1", "mission_fluence": "cm^-2 MeV^-1"}


def validate_grid(record, species, kind, binned):
    points, _, edges = AXES[species]
    x, y = np.asarray(record["x"]), np.asarray(record["y"])
    if (
        record["unit"] != UNITS[kind]
        or x.shape != y.shape
        or not np.isfinite(y).all()
        or np.any(y < 0)
    ):
        raise ValueError(f"{species} {kind}: invalid units or values")
    if binned:
        bounds = np.asarray(edges)
        if not np.array_equal(record["edges"], bounds) or not np.array_equal(
            x, np.sqrt(bounds[:-1] * bounds[1:])
        ):
            raise ValueError("Expected native AE8/AP8 intervals")
    elif record.get("edges") is not None or not np.array_equal(x, points):
        raise ValueError("Expected IRENE point energies")
    return y


def belt_input(record, species, kind, binned) -> Spectrum1D:
    """Rebuild the five-year 4.10.1 input for diagnostic transport, never for export."""
    validate_grid(record, species, kind, binned)
    particle = Particle(species)
    if binned:
        model = mcilwain.McIlwainAe8Ap8ErbModel
        docs = (model.document, mcilwain.AE8_AP8_FIELDS_DOCUMENT)
        data = (*AE8_AP8_MAP_DATASET_REFS[particle], ERB_WOLF_DATASET_REF)
        params = tuple((k, v) for k, v in record["support"].items() if k.startswith("radbelt_"))
    else:
        model = irene.IreneMissionErbModel
        docs = (model.document,)
        name = "AP9" if particle is Particle.PROTON else "AE9"
        data = (
            f"{name}V15_runtime_tables.mat",
            "igrfDB.h5",
            "fastPhi_net.mat",
            "fast_hmin_net.mat",
        )
        params = (
            ("source_energy_interpolation", "piecewise_linear"),
            irene._transport_parameter(particle),
        )
    return _erb_spectrum(
        energies_mev=tuple(record["x"]),
        values=tuple(record["y"]),
        bin_edges=tuple(record["edges"]) if binned else None,
        quantity=(
            SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
            if kind == "maximum_flux"
            else SpectrumQuantity.DIFFERENTIAL_FLUENCE
        ),
        y_unit=Unit(record["unit"]),
        particle=particle,
        product_kind=RadiationProductKind(kind),
        mission_seconds=SECONDS,
        model=f"{model.model}:{species}:{kind}",
        version=model.version,
        document_refs=docs,
        dataset_refs=data,
        transformation_name="ae8_ap8_orbit_spectrum" if binned else "irene_orbit_spectrum",
        sampling_parameters=params,
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("4.10 orbital replay only; source limitations still apply.",),
    )


def check_envelope(x, knots, peak, fluence):
    """Between knots, integrals are affine and a maximum of affine functions is convex."""
    if np.any(fluence > peak * SECONDS * (1 + 1e-12)):
        raise ValueError("Fluence above peak times the complete mission")
    i = np.searchsorted(x, knots)
    if i[0] != 0 or i[-1] != len(x) - 1 or not np.array_equal(x[i], knots):
        raise ValueError("Missing IRENE energy knot")
    np.testing.assert_allclose(fluence, np.interp(x, knots, fluence[i]), rtol=1e-12, atol=0)
    interior = np.setdiff1d(np.arange(len(x)), i)
    w = (x[interior] - x[interior - 1]) / (x[interior + 1] - x[interior - 1])
    chord = (1 - w) * peak[interior - 1] + w * peak[interior + 1]
    if np.any(peak[interior] > chord * (1 + 1e-12)):
        raise ValueError("Nonconvex peak between native knots")


def areas(x, y, edges):
    if edges is not None:
        return np.diff(edges) * y
    return np.diff(x) * (y[:-1] + y[1:]) / 2


def difference(record, reference):
    """Integral and band errors from the same energies. Joint zeros have no percentage."""
    x = np.asarray(record["x"])
    y, ref = np.asarray(record["y"]), np.asarray(reference["y"])
    a, b = (areas(x, v, record.get("edges")) for v in (y, ref))
    denom = fsum(b)
    nz = ref > 0
    rel = np.divide(y - ref, ref, out=np.zeros_like(ref, dtype=float), where=nz)
    worst = np.argmax(abs(rel))
    return dict(
        reference_integral=denom,
        change=(fsum(a) - denom) / denom if denom else None,
        absolute_change=fsum(abs(a - b)) / denom if denom else None,
        max_relative=rel[worst] if nz.any() else None,
        worst_mev=x[worst] if nz.any() else None,
        over_10=int(np.count_nonzero(abs(rel) > 0.1)),
        both_zero=int(np.sum(~nz & (y == 0))),
        one_zero=int(np.count_nonzero(nz != (y > 0))),
        last_band_change=abs(a[-1] - b[-1]) / denom if denom else None,
    )


def fast_results(root, name):
    """Use only the successful attempts in the frozen 4.10 series."""
    fast, hashes, first = {}, {}, {}
    for mode, kind in PRODUCTS.items():
        report = receipt(root, f"{name}_9_{mode}", MATRIX)
        hashes[mode] = report["sha256"]
        for sp in AXES:
            meta = report["support"][sp]
            if (
                meta["irene_window"] != "representative_turns"
                or meta["irene_flux"] != "Mean/1PtDiff"
                or meta["irene_version"] != "1.58.001"
                or float(meta["irene_window_seconds"]) != SECONDS
                or not isclose(float(meta["irene_quadrature_weight_sum_s"]), SECONDS, rel_tol=1e-12)
            ):
                raise ValueError(f"{name}: wrong mission or source")
            shared = {
                k: v
                for k, v in meta.items()
                if not k.startswith("irene_peak_") and k != "irene_operator"
            }
            if first.setdefault(sp, shared) != shared:
                raise ValueError(f"{name}: different time samples or files between modes")
            fast[f"{sp} {kind}"] = report["belts"][sp]
    return fast, hashes


def all_turns(root, name, hashes, outputs):
    key = name + "_dense"
    if not (root / "done" / f"{key}.json").exists():
        return None
    d = receipt(root, key, MATRIX)
    if d["fast_sha256"] != hashes:
        raise ValueError(f"{name}: different fast input")
    ref = d["reference"]
    if name in CALIBRATION:
        matrix = _read(outputs / "irene_43_matrix_v3.json", AP9_INDEX)
        sha = matrix["runs"][name + "2"]
        case = _read(outputs / f"irene_43_{name}_2_v3.json", sha, canonical=True)
        _irene(case, name)
        if ref != {"origin": "step43_scale2", "sha256": sha} or any(
            row[k] != case["spectra"][label][k]
            for label, row in d["dense"].items()
            for k in ("x", "y", "unit")
        ):
            raise ValueError(f"{name}: wrong calibration result")
    else:
        meta = ref["metadata"]
        if (
            ref["origin"] != "local_scale2"
            or meta["irene_window"] != "full_mission"
            or meta["irene_time_scale"] != "2"
            or not isclose(float(meta["irene_quadrature_weight_sum_s"]), SECONDS, rel_tol=1e-12)
        ):
            raise ValueError(f"{name}: wrong dense reference")
    return d["dense"]


def maps_pair(folder, name):
    report = load(folder / f"{name}.json")
    if (
        report["orbit"] != name
        or report["version"] != mcilwain.McIlwainAe8Ap8ErbModel.version
        or [g["scale"] for g in report["grids"]] != [1, 2]
    ):
        raise ValueError(f"{name}: wrong McIlwain version or grids")
    return tuple(g["spectra"] for g in report["grids"])


def rows(name, binned, source, ref):
    for sp, (points, knots, _) in AXES.items():
        for spectra in (source, ref):
            if spectra is None:
                continue
            peak, fluence = (
                validate_grid(spectra[f"{sp} {kind}"], sp, kind, binned)
                for kind in PRODUCTS.values()
            )
            if not binned:
                check_envelope(np.asarray(points), knots, peak, fluence)
        for kind in PRODUCTS.values():
            label = f"{sp} {kind}"
            r = source[label]
            y = np.asarray(r["y"])
            support = r.get("support", {})
            if binned and (
                not {"radbelt_trace_support", "radbelt_map_support"} <= support.keys()
                or (kind == "mission_fluence" and "radbelt_joint_time_fraction" not in support)
            ):
                raise ValueError(f"{name} {label}: missing map coverage")
            row = dict(
                orbit=name,
                model="AE8/AP8" if binned else "AE9/AP9",
                species=sp,
                kind=kind,
                channels=len(y),
                zeros=int(np.sum(y == 0)),
                integral=fsum(areas(np.asarray(r["x"]), y, r.get("edges"))),
                trace=support.get("radbelt_trace_support"),
                maps=support.get("radbelt_map_support"),
                joint_time=support.get("radbelt_joint_time_fraction"),
                reference="pending" if ref is None else "refined" if binned else "all_turns",
            )
            if ref is not None:
                row.update(difference(r, ref[label]))
            yield row


def audit(queue, maps, outputs, target):
    from scripts.check_irene_reduction410 import replay

    if target.exists():
        raise FileExistsError(target)
    for folder, pin in ((queue, MATRIX), (maps, MAPS)):
        manifest = folder / "manifest.json"
        if digest(manifest) != pin or load(manifest)["orbits"] != {
            k: list(v) for k, v in ORBITS.items()
        }:
            raise ValueError(f"{folder.name}: unexpected matrix")
    spectra, blocks = [], []
    for name in ORBITS:
        spectra.extend(rows(name, True, *maps_pair(maps, name)))
        fast, hashes = fast_results(queue, name)
        dense = all_turns(queue, name, hashes, outputs)
        spectra.extend(rows(name, False, fast, dense))
        for full, values in ((False, fast), (True, dense)):
            if values is not None and not (full and name in CALIBRATION):
                check = replay(queue / "cache", name, full, values)
                blocks.append(dict(orbit=name, series="dense" if full else "fast", **check))
        print(name, "fast + dense" if dense is not None else "fast only", flush=True)
    target.mkdir(exist_ok=False)
    store_csv(target / "spectra.csv", spectra)
    store_csv(target / "blocks.csv", blocks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "outputs",
        type=Path,
        help="Local artifacts with validation/s410_v1 and validation/map410_v6b",
    )
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    base = args.outputs / "validation"
    audit(base / "s410_v1", base / "map410_v6b", args.outputs, args.target)
