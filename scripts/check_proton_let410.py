"""4.10.3: independently invert Si LET branches against the 4.10.2 protons."""

import argparse
from math import fsum
from pathlib import Path

import numpy as np

from radar.core.spectra import ShieldingDescriptor, Spectrum1D
from radar.core.types import (
    AssessmentMode, Particle, RadiationSource, SpectrumLocation, SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.erb.proton_let import calculate_erb_proton_let_diagnostic
from radar.proton_let_tables import proton_let_diagnostic_output_table
from radar.shielding.proton_let_diagnostic import calculate_proton_let_diagnostic
from radar.shielding.resources import load_normative_proton_si_let_table
from scripts.check_ion_balances import difference, integrate, require
from scripts.check_primary_al410 import counts
from scripts.compare_spectra410 import store_csv
from scripts.run_stage410 import load
from scripts.stage410_plan import AL_DEPTHS, MODES, ORBITS

SOURCES = ("sep", "gcr", "ap8", "ap9")
DEPTHS = (0., *AL_DEPTHS)


def inverse_counts(source, energy, stopping, edges):
    """Invert whole monotone runs; integrate on their energy preimages.

    Unlike forward deposition, this needs no Si knots inside an output bin.
    A constant run on an edge belongs to the right bin (last edge inclusive).
    """
    x = np.asarray(energy)
    y = np.asarray(stopping)
    domain = source["edges"] or source["x"]
    require(x[0] <= domain[0] < domain[-1] <= x[-1], "uncovered Si energy")
    require(edges[0] <= min(y) <= max(y) <= edges[-1], "uncovered LET")
    turns = np.flatnonzero(np.diff(np.sign(np.diff(y)))) + 1
    result = np.zeros(len(edges) - 1)
    for i, j in zip(np.r_[0, turns], np.r_[turns, len(x) - 1], strict=True):
        a, b = x[i:j+1], y[i:j+1]
        if b[0] == b[-1]:
            k = min(len(result) - 1, np.searchsorted(edges, b[0], side="right") - 1)
            result[k] += counts(source, [a[0], a[-1]])[0]
        elif b[0] < b[-1]:
            result += counts(source, np.interp(edges, b, a))
        else:
            roots = np.interp(edges, b[::-1], a[::-1])
            result += counts(source, roots[::-1])[::-1]
    return result


def diagnostic(s, model, mode, d, table):
    """Run the same conversion and diagnostic table builder used by output 13–15."""
    source = RadiationSource.ERB if model.startswith("ap") else RadiationSource(model)
    peak = mode == "peak"
    quantity = SpectrumQuantity.DIFFERENTIAL_FLUENCE
    if peak:
        quantity = (SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX if source is RadiationSource.SEP
                    else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX)
    edges = tuple(s["edges"]) if s["edges"] else None
    require(bool(edges) == (d > 0 or model == "ap8"), "unexpected proton energy basis")
    spec = Spectrum1D(
        x=tuple(s["x"]), y=tuple(s["y"]), x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        source=source, particle=Particle.PROTON, quantity=quantity, model=model,
        assessment_mode=AssessmentMode(mode), location=SpectrumLocation.BEHIND_SHIELD,
        shielding=ShieldingDescriptor("Al", d), bin_edges=edges,
        ordinate_basis=(SpectrumOrdinateBasis.BIN_AVERAGE if edges
                        else SpectrumOrdinateBasis.POINT_SAMPLE),
    )
    convert = (calculate_erb_proton_let_diagnostic if source is RadiationSource.ERB
               else calculate_proton_let_diagnostic)
    output = proton_let_diagnostic_output_table(
        table_id=f"{source.value}_proton_let_behind_al", source=source, thickness=d,
        diagnostic=convert(spec, table), mode=AssessmentMode(mode), metadata={},
    )
    meta = dict(output.metadata)
    require(meta["source"] == source.value and meta["particle"] == "proton"
            and meta["assessment_mode"] == mode and meta["let_role"] == "proton_diagnostic"
            and meta["stopping_component_used"] == "electronic_only"
            and meta["normative_export_allowed"] == "false"
            and float(meta["shielding_areal_density_g_cm2"]) == d
            and float(meta["omitted_energy_integral"]) == 0., output.table_id)
    curve = integrate(output, incident=False, let=True, peak=peak)
    difference(curve.area, float(meta["covered_energy_integral"]), output.table_id)
    return curve, np.array([row.cells for row in output.rows]).T


def shape(actual, reference):
    """Require the same support, masses, density distribution and all edge tails."""
    require(np.array_equal(actual == 0, reference == 0), "unpaired proton LET zero")
    n = np.count_nonzero(reference)
    total = fsum(reference)
    if not n:
        return dict(nonzero=0, l1=None, max_relative=None, max_tail=None)
    delta = abs(actual - reference)
    l1 = fsum(delta) / total
    require(l1 <= 1e-10, "proton LET distribution")
    pos = reference > 0
    relative = np.max(delta[pos] / reference[pos])
    a, b = (np.cumsum(v[::-1])[::-1] for v in (actual, reference))
    tail = np.max(abs(a[b > 0] / b[b > 0] - 1))
    require(max(relative, tail) <= 1e-9, "proton LET channels or tails")
    return dict(nonzero=n, l1=l1, max_relative=relative, max_tail=tail)


def check(s, model, mode, depth, table):
    curve, (x, y) = diagnostic(s, model, mode, depth, table)
    actual = np.asarray(curve.counts)
    edges = np.asarray(curve.edges)
    stop = table.let_electronic_mev_cm2_mg
    ref = inverse_counts(s, table.energy_mev, stop, edges)
    totals = counts(s, [table.energy_mev[0], table.energy_mev[-1]])[0]
    balance = difference(curve.area, totals, "proton LET number")
    metrics = shape(actual, ref)
    # Averaging an edge bin is not proof of particles beyond the Si extrema.
    # Quantify only what a re-integration of this constant histogram would imply.
    low, high = min(stop), max(stop)
    require(edges[0] <= low < edges[1] and edges[-2] < high <= edges[-1], "Si extrema")
    row = dict(
        channels=len(y), integral=curve.area, balance=balance, **metrics,
        peak_let=x[y.argmax()] if curve.area else None,
        below_min_share=y[0] * (low - edges[0]) / curve.area if curve.area else None,
        above_max_share=y[-1] * (edges[-1] - high) / curve.area if curve.area else None,
    )
    return row, edges, x, y


def spectra(source):
    require(tuple(s["depth"] for s in source["layers"]) == AL_DEPTHS, "incorrect Al depths")
    yield 0., source
    for s in source["layers"]:
        require(s["edges"][0] == 0.01, "expected 10 keV exit grid")
        # Use the saved total in production; independently add the two inputs.
        pair = np.asarray(s["survived"]) + np.asarray(s["secondary"])
        np.testing.assert_array_equal(s["total"], pair)
        yield s["depth"], dict(x=s["x"], y=s["total"], edges=s["edges"])


def run(raw, output, curves, orbits=tuple(ORBITS)):
    table = load_normative_proton_si_let_table()
    rows, densities = [], []
    edges = centers = None
    for orbit in orbits:
        data = load(raw / f"{orbit}.json")
        for mode in MODES:
            for model in SOURCES:
                for d, s in spectra(data[mode][model]):
                    row, e, x, y = check(s, model, mode, d, table)
                    if edges is None:
                        edges, centers = e, x
                    require(np.array_equal(e, edges) and np.array_equal(x, centers),
                            "proton LET grid changed")
                    rows.append(dict(orbit=orbit, mode=mode, source=model, depth=d, **row))
                    densities.append(y)
        print(orbit, len(rows), flush=True)
    axes = dict(orbits=orbits, modes=MODES, sources=SOURCES, depths=DEPTHS)
    sizes = tuple(map(len, axes.values()))
    with curves.open("xb") as f:
        np.savez_compressed(f, **axes, edges=edges, x=centers,
                            density=np.asarray(densities).reshape(*sizes, -1))
    store_csv(output, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("curves", type=Path)
    args = cli.parse_args()
    run(args.raw, args.output, args.curves)
