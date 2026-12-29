"""4.10: compare the shape, not just the integral, on nested proton grids.

No IRENE calls. One combination per orbit, source, mode and Al depth. The
only changed parameter is the input energy grid, not the output histogram.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path

import numpy as np

from radar.core.constants import PROTON_BAND_EDGES_MEV
from radar.core.types import RadiationProductKind as Kind
from radar.gcr.model import GcrModelInput
from radar.gcr.penetration import apply_ost_geomagnetic_penetration_to_gcr_products
from radar.gcr.shielding import calculate_gcr_proton_shielding_spectrum
from radar.local_cache import local_cache
from radar.report_io import write_new_json_report
from radar.shielding.mission_grids import mission_source_models
from radar.shielding.sep_proton import calculate_sep_proton_shielding_spectrum
from radar.solar_activity.model import build_calculation_solar_activity
from radar.version import __version__
from scripts.check_proton_union410 import solar_protons, transport
from scripts.stage410_plan import Case, DEPTHS, ORBITS


def _areas(spectrum, edges):
    """Integrate original knots; never resample a histogram at bin centres."""
    x = np.asarray(spectrum.x)
    y = np.asarray(spectrum.y)
    if not np.all(np.isfinite(y) & (y >= 0)):
        raise ValueError("Invalid spectral density.")
    if spectrum.bin_edges is not None:
        if spectrum.bin_edges != edges:
            raise ValueError("Exit channels differ.")
        return y * np.diff(edges)
    index = np.searchsorted(x, edges)
    if index[0] != 0 or index[-1] != len(x) - 1 or not np.array_equal(x[index], edges):
        raise ValueError("Incident grids are not nested on the same support.")
    panels = (y[:-1] + y[1:]) * 0.5 * np.diff(x)
    return np.add.reduceat(panels, index[:-1])


def _stats(edges, a, b):
    """Keep both zeros unscored and report one-sided zeros explicitly."""
    ref = fsum(b)
    errors = abs(a - b)
    ratios = np.divide(errors, b, where=b > 0, out=np.zeros_like(b))
    i = int(errors.argmax())
    paired = (a > 0) & (b > 0)
    j = int(np.where(paired, ratios, 0).argmax())
    single = np.flatnonzero((a == 0) != (b == 0))
    flagged = np.flatnonzero(paired & (ratios >= 0.01))

    def cell(k):
        return dict(low=edges[k], high=edges[k + 1], working=float(a[k]), refined=float(b[k]),
                    relative=float(ratios[k]) if b[k] else None,
                    share_of_total=float(errors[k]) / ref if ref else None)

    return dict(
        total=fsum(a), refined=ref,
        absolute_sum_over_total=fsum(errors) / ref if ref else None,
        comparable=int(np.count_nonzero(paired)),
        both_zero=int(np.count_nonzero((a == 0) & (b == 0))),
        single_zero=[cell(k) for k in single],
        over_one_percent=len(flagged),
        flagged=[cell(k) for k in flagged],
        worst_share=cell(i) if errors[i] else None,
        worst_relative=cell(j) if paired[j] and ratios[j] else None,
    )


def _bands(spectrum, cuts):
    if spectrum.bin_edges is None:
        x = np.union1d(spectrum.x, cuts)
        y = np.interp(x, spectrum.x, spectrum.y)
        area = (y[:-1] + y[1:]) * 0.5 * np.diff(x)
    else:
        x = np.asarray(spectrum.bin_edges)
        if not set(cuts).issubset(x):
            raise ValueError("A band boundary bisects an averaged exit channel.")
        area = np.asarray(spectrum.y) * np.diff(x)
    return np.add.reduceat(area, np.searchsorted(x, cuts[:-1]))


def compare(working, refined):
    edges = working.bin_edges or working.x
    if (working.bin_edges is None) != (refined.bin_edges is None):
        raise ValueError("Mixed ordinate types.")
    cuts = tuple(sorted({edges[0], edges[-1],
                         *(e for e in PROTON_BAND_EDGES_MEV if edges[0] < e < edges[-1])}))
    channels, bands = [], []
    for s in (working, refined):
        a = _areas(s, edges)
        b = _bands(s, cuts)
        if not all(isclose(fsum(v), s.integral_conserved(), rel_tol=1.e-12) for v in (a, b)):
            raise ValueError("Spectrum area changed.")
        channels.append(a)
        bands.append(b)
    tails = [np.cumsum(v[::-1])[::-1] for v in bands]
    return dict(native=_stats(edges, *channels), bands=_stats(cuts, *bands),
                thresholds=[dict(energy=e, working=float(v), refined=float(w))
                            for e, v, w in zip(cuts[:-1], *tails, strict=True)])


def gcr_protons(case, *, include_refined=True):
    cfg = case.expected()
    solar = build_calculation_solar_activity(cfg)
    result = {}
    for level in ((2, 4) if include_refined else (2,)):
        model = replace(mission_source_models(cfg, level=level)[1], symbols=("H",))
        if level == 4:
            # Same union as LocalMissionGL4._axes: retain the actual cutoff nodes.
            working = result[2, Kind.MAXIMUM_FLUX].x
            union = tuple(sorted(set(model.proton_energy_grid_mev).union(working)))
            model = replace(model, proton_energy_grid_mev=union)
        raw = model.calculate(GcrModelInput(cfg.mission, solar)).products
        flux = apply_ost_geomagnetic_penetration_to_gcr_products(config=cfg, products=raw)
        for kind in (Kind.MAXIMUM_FLUX, Kind.MISSION_FLUENCE):
            result[level, kind], = (p.spectrum for p in flux.products if p.kind == kind
                                    and "integral" not in p.spectrum.quantity.value)
    return result


def refined_backend(tables):
    # Local GL4 stores only the first basis on the shared two-level partition.
    # Exchange the bases while retaining the same panel boundaries. Separate cache.
    gl = tables.mission_gl4
    axes = gl.inputs.copy()
    for source in ("sep", "gcr"):
        a, b = source + "2", source + "4"
        axes[a], axes[b] = axes[b], axes[a]
    identity = gl.depth_identity + b"\nvalidation-grid-doubling"
    return replace(tables, mission_gl4=replace(
        gl, inputs=axes, kernels={}, depth_identity=identity, fingerprint=sha256(identity).hexdigest(),
    ))


def run(orbits):
    rows = []
    for orbit in orbits:
        case = Case(orbit, "8", "cumulative")
        tables = transport(case)
        backends = (tables, refined_backend(tables))
        for source, inputs, fn, peak in (
            ("sep", solar_protons, calculate_sep_proton_shielding_spectrum, Kind.PEAK_FLUX),
            ("gcr", gcr_protons, calculate_gcr_proton_shielding_spectrum, Kind.MAXIMUM_FLUX),
        ):
            spectra = inputs(case)
            for mode, kind in (("peak", peak), ("cumulative", Kind.MISSION_FLUENCE)):
                for d in (0., *DEPTHS):
                    pair = [
                        fn(spectrum=spectra[level, kind], thickness_g_cm2=d, tables=tb).total
                        for level, tb in zip((2, 4), backends, strict=True)
                    ]
                    rows.append(dict(orbit=orbit, mode=mode, source=source, depth=d, **compare(*pair)))
        print(orbit, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--orbit", choices=ORBITS, action="append")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report file.")
    with local_cache(args.cache):
        rows = run(args.orbit or ORBITS)
    write_new_json_report(args.output, dict(
        version=__version__, scope="proton_input_grid_2_vs_4", rows=rows,
        normative_export_allowed=False,
    ))
