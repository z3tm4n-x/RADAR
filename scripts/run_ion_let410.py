"""4.10.3: retain the actual CATIMA products for independent LET checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from radar.core.aggregate_spectral_bins import sum_shielded_spectral_bins
from radar.core.types import AssessmentMode, LetSpectrumRole, Particle
from radar.core.units import Unit
from radar.gcr.pipeline_shielding import calculate_gcr_shielding_let_products_for_thickness as gcr
from radar.sep.pipeline_shielding import calculate_sep_shielding_let_products_for_thickness as sep
from radar.shielding.hze_policy import DEFAULT_HZE_LET_EDGES, load_default_catima
from radar.shielding.resources import load_normative_shielding_tables
from radar.version import __version__
from scripts.check_ion_balances import require
from scripts.check_ions_al410 import IONS, ZERO, orbital_ions
from scripts.stage410_plan import AL_DEPTHS, MODES, ORBITS

DEPTHS = (0., *AL_DEPTHS)
OPERATORS = {"sep": sep, "gcr": gcr}
STANDARD = (1., 5., 10., 20., 40., 60., 100.)
# Interior cuts near turning points of He, O and Fe, not device sensitivities.
PROBES = (0.0067, 1.53, 1.55, 7.4, 30.)
EDGES = np.asarray(DEFAULT_HZE_LET_EDGES)
MID = EDGES[:-1] + np.diff(EDGES) / 2
FINE = np.unique(np.concatenate((EDGES, MID, STANDARD, PROBES)))


@lru_cache(maxsize=2)
def resources(refine=False):
    hze = load_default_catima()
    if refine:
        hze = replace(hze, let_edges=tuple(map(float, FINE)))
    return hze, load_normative_shielding_tables(include_hze=False)


def check_spectrum(s, src, mode, d, role, edges):
    unit = Unit.DIFFERENTIAL_LET_FLUX if mode == "peak" else Unit.DIFFERENTIAL_LET_FLUENCE
    require(
        s.particle is Particle.HZE and s.let_role is role and s.source.value == src
        and s.assessment_mode.value == mode and s.x_unit == Unit.LET and s.y_unit == unit
        and s.ordinate_basis.value == "bin_average" and s.bin_edges == edges
        and s.shielding.areal_density_g_cm2 == d,
        f"{src} {mode} Al={d} LET metadata",
    )


def layer(products, src, mode, d, data, refine):
    hze, tables = resources(refine)
    result = OPERATORS[src](
        products=products, thickness_g_cm2=d, tables=tables, hze_transport=hze,
    )
    (aggregate,) = result.let_products
    check_spectrum(aggregate.spectrum, src, mode, d, LetSpectrumRole.HZE_DIRECT_ION, hze.let_edges)
    pending = IONS[src].copy()
    spectra, integrals = {}, {}
    for case in result.hze_transport_result.cases:
        z = case.z
        pending.remove(z)
        if z in ZERO:
            require(case.source_zero_by_model and case.let_product is None, f"{src} Z={z}")
            continue
        s = case.let_product.spectrum
        check_spectrum(s, src, mode, d, LetSpectrumRole.HZE_SPECIES, hze.let_edges)
        require(s.species.atomic_number == z, f"{src} Z={z} identity")
        spectra[z] = s.y
        energy = case.energy_product.spectrum
        if d == 0:
            x, y = data[f"{mode}_{src}_{z}"]
            require(np.array_equal(energy.x, x) and np.array_equal(energy.y, y), "identity")
            integrals[z] = np.diff(x) @ ((y[1:] + y[:-1]) / 2)
        else:
            integrals[z] = np.diff(energy.bin_edges) @ energy.y
    require(not pending, f"{src}: missing {pending}")
    return aggregate.spectrum, [spectra[z] for z in sorted(spectra)], [
        integrals[z] for z in sorted(spectra)
    ]


def record(name, folder, refine):
    products = orbital_ions(name)
    hze, _ = resources(refine)
    data = dict(version=__version__, digest=hze.dataset.sha256, orbit=name,
                edges=hze.let_edges, depths=DEPTHS)
    for mode in MODES:
        sources = {}
        for src, items in products.items():
            selected = tuple(p for p in items if p.spectrum.particle is Particle.HZE
                             and p.spectrum.assessment_mode is AssessmentMode(mode)
                             and p.spectrum.quantity.value in ("differential_fluence",
                                 "peak_differential_flux", "maximum_differential_flux"))
            for p in selected:
                s = p.spectrum
                z = s.species.atomic_number
                if z in ZERO:
                    require(not any(s.y), f"{src} Z={z} model zero")
                else:
                    data[f"{mode}_{src}_{z}"] = np.asarray([s.x, s.y])
            results = [layer(selected, src, mode, d, data, refine) for d in DEPTHS]
            sources[src], by_z, areas = zip(*results, strict=True)
            data[f"{mode}_{src}_ions"] = np.asarray(by_z)
            data[f"{mode}_{src}_energy"] = np.asarray(areas)
            data[f"{mode}_{src}"] = np.asarray([s.y for s in sources[src]])
        sums = []
        for pair in zip(sources["sep"], sources["gcr"], strict=True):
            total = sum_shielded_spectral_bins(pair)
            require(total.bin_edges == hze.let_edges and not total.support_truncated,
                    f"{name} {mode} total")
            sums.append(total.y)
        data[f"{mode}_sum"] = np.asarray(sums)
    with (folder / f"{name}.npz").open("xb") as stream:
        np.savez_compressed(stream, **data)
    return name


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--refine", action="store_true", help="Split all cells and insert LET cuts")
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(record, ORBITS, [args.folder] * len(ORBITS), [args.refine] * len(ORBITS)):
            print(name, flush=True)
