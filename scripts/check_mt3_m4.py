"""M4 diagnostic: fold actual orbital spectra, keeping GL4 secondaries unchanged."""

from pathlib import Path
import json
import re
import hashlib
import numpy as np
from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationSource, SpectrumQuantity, SpectrumOrdinateBasis
from radar.core.units import Unit
from radar.report_io import write_new_json_report
from radar.shielding.mission_gl4 import MissionGL4
from radar.shielding.mission_grids import GCR, SEP
from radar.shielding.proton_al_survival import (
    AVOGADRO_CONSTANT_MOL_INV,
    BARN_CM2,
    AL27_MOLAR_MASS_G_MOL,
    apply_proton_nonelastic_survival_to_primary_spectrum,
)
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_al27_nonelastic_cross_section_table,
)

BASIS_SHA = "f2b3e0cafacd243bf5e18fd51d7f1aaefa8795162f444e2ce17f1c9a51e92d28"
stop = load_normative_proton_al_range_table()
xs = load_normative_al27_nonelastic_cross_section_table()
k = AVOGADRO_CONSTANT_MOL_INV * BARN_CM2 / AL27_MOLAR_MASS_G_MOL
BAR_SHA = "0d0102fec187f53ae187ea550181fb1f528913ec496f3a546c2983f1a017034c"


def extract(raw, name):
    txt = re.sub(r"//[^\n]*", "", raw.decode())
    body = re.search(name + r"\[45\]\s*=\s*\{([^}]+)\}", txt)[1]
    result = np.fromstring(body.strip(), sep=",")
    assert result.size == 45
    return result


# Exact primitive in path length for piecewise linear E(R) and sigma(E).
def primitive(e, a):
    knots = np.union1d(e, stop.energy_mev)
    knots = knots[(knots >= e[0]) & (knots <= min(e[-1], stop.energy_mev[-1]))]
    r = np.interp(knots, stop.energy_mev, stop.range_g_cm2)
    s = np.interp(knots, e, a)
    f = np.r_[0.0, np.cumsum(np.diff(r) * (s[1:] + s[:-1]) * 0.5)]

    def integrate(u):
        z = np.clip(u, r[0], r[-1])
        i = np.clip(np.searchsorted(r, z) - 1, 0, len(r) - 2)
        return f[i] + (z - r[i]) * (s[i] + np.interp(z, r, s)) * 0.5

    return integrate


r200 = stop.range_at_energy(200.0)
tendl = primitive(xs.energy_mev, xs.sigma_barn)

assert not xs.discontinuities and stop.energy_at_range(r200 - 10) > xs.energy_mev[0]


def loss(s, edges, d, order, energy, high):
    """Partition at source/exit knots, 200 MeV on entry and exit, and 3 GeV."""
    domain = s.bin_edges or s.x
    assert domain[-1] < 91000
    mapped = np.clip(
        np.interp(edges, stop.energy_mev, stop.range_g_cm2) + d,
        r200,
        stop.range_at_energy(domain[-1]),
    )
    endpoints = np.interp(mapped, stop.range_g_cm2, stop.energy_mev)
    assert endpoints[0] == 200 and endpoints[-1] == domain[-1]
    cuts = np.unique(
        np.concatenate([domain, endpoints, energy, [stop.energy_at_range(r200 + d), 3000.0]])
    )
    cuts = cuts[(cuts >= 200) & (cuts <= domain[-1])]
    x, w = np.polynomial.legendre.leggauss(order)
    a, b = cuts[:-1, None], cuts[1:, None]
    en = (a + b + (b - a) * x) * 0.5
    weight = (b - a) * 0.5 * w
    if s.bin_edges:
        src = np.asarray(s.y)[np.searchsorted(s.bin_edges, en) - 1]
    else:
        src = np.interp(en, s.x, s.y)
    mass = src * weight
    r = np.interp(en, stop.energy_mev, stop.range_g_cm2)
    low = tendl(r) - tendl(r - d)
    above = high(r) - high(r - d)
    const = xs.sigma_barn[-1] * np.minimum(d, r - r200)
    idx = np.searchsorted(endpoints, en, side="right") - 1
    assert idx.min() >= 0 and idx.max() < edges.size - 1

    def project(values):
        return np.bincount(idx.ravel(), weights=(mass * values).ravel(), minlength=len(edges) - 1)

    return np.array(
        [
            project(1.0),
            project(en > 3000),
            project(-np.expm1(-k * low)),
            project(-np.expm1(-k * (low + above))),
            project(-np.expm1(-k * (low + const))),
        ]
    )


def meta(t):
    return {i["key"]: i["value"] for i in t["metadata"]}


def spectrum(t, mode):
    m = meta(t)
    bins = tuple(json.loads(m["bin_edges"])) if m.get("bin_edges") else None
    return Spectrum1D(
        x=tuple(i["x"] for i in t["rows"]),
        y=tuple(i["value"] for i in t["rows"]),
        x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUENCE if mode == "cumulative" else Unit.DIFFERENTIAL_FLUX,
        quantity=SpectrumQuantity(m["quantity"]),
        particle=Particle.PROTON,
        source=RadiationSource(m["source"]),
        model="m4_check",
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE
        if bins
        else SpectrumOrdinateBasis.POINT_SAMPLE,
        bin_edges=bins,
    )


def values(t):
    return np.array([i["value"] for i in t["rows"]]), np.array(json.loads(meta(t)["bin_edges"]))


def replay(p, basis, energy, high, hashes):
    orbit, b, mode, _ = p.stem.split("_")
    raw = p.read_bytes()
    hashes[p.name] = hashlib.sha256(raw).hexdigest()
    project = json.loads(raw)
    del raw
    cfg = project["calculation_config"]
    if (
        cfg["assessment_mode"] != mode
        or cfg["kp"] != 3
        or cfg["mission"]["launch_year"] != 2026
        or cfg["mission"]["lifetime_years"] != 5
        or cfg["mission"]["sep_exceedance_probability"] != 0.1
        or cfg["methodology"]["profile"]
        != {"8": "ost_with_ae8_ap8_mcilwain", "9": "ost_with_irene_erb"}[b]
    ):
        raise ValueError(f"Unexpected mission or model: {p.name}")
    ref = {
        "LEO": (400.0, 400.0, 51.6),
        "GEO": (35786.0, 35786.0, 0.0),
        "HEO": (500.0, 39700.0, 63.4),
    }
    assert (
        tuple(
            cfg["orbit"][key]
            for key in ("perigee_altitude_km", "apogee_altitude_km", "inclination_deg")
        )
        == ref[orbit]
    )
    tabs = {t["table_id"]: t for t in project["calculation_result"]["output_tables"]}
    src = {
        m["source"]: spectrum(t, mode)
        for t in tabs.values()
        if (m := meta(t)).get("particle") == "proton" and m.get("location") == "on_orbit"
    }
    index = {
        (r["thickness_g_cm2"], int(r["item"])): r["table_id"]
        for r in tabs["required_spectral_coverage"]["rows"]
    }
    for d in (0.01, 0.1, 1.0, 3.0, 10.0):
        total, common = values(tabs[index[d, 9]])
        acc = np.zeros(9)
        for n, i in [("sep", 6), ("gcr", 7), ("erb", 8)]:
            s = src[n]
            key = n + "2" if i != 8 else "ap" + b
            old, edges = values(tabs[index[d, i]])
            primary = apply_proton_nonelastic_survival_to_primary_spectrum(
                spectrum=s,
                stopping_table=stop,
                cross_section_table=xs,
                thickness_g_cm2=d,
                output_energy_centers_mev={"sep": SEP, "gcr": GCR}.get(n),
                reconstruct_bins=s.bin_edges is not None,
            )
            assert tuple(edges) == basis.outputs[key[:3]] == primary.bin_edges
            assert tuple(basis.inputs[key]) == (s.bin_edges or s.x)
            counts = np.einsum("i,ij->j", s.y, basis.kernels[key, d].counts)
            width = np.diff(edges)
            visible = np.diff(np.clip(edges, common[0], common[-1])) / width
            unchecked = dict(primary.transformation_chain[-1].parameters)
            raw = json.loads(unchecked["mt3_unknown_upper_density_by_bin"])
            unknown = width * [raw.get(str(j), 0.0) for j in range(len(width))]
            data = loss(s, edges, d, 8, energy, high)
            dbl = loss(s, edges, d, 16, energy, high)
            np.testing.assert_allclose(data[0], unknown, rtol=1.0e-9, atol=1e-14)
            upper = width * primary.y + counts
            mat = np.vstack((width * old, upper, counts, data, abs(data[3] - dbl[3])))
            acc += mat @ visible
            yield row(orbit, b, mode, d, n, mat.sum(axis=1))
        np.testing.assert_allclose(acc[0], total @ np.diff(common), rtol=1.0e-10, atol=0.0)
        yield row(orbit, b, mode, d, "sum", acc)


def row(o, b, m, d, n, v):
    old, upper, secondary, unknown, beyond, low, bar, fixed, error = v
    # Baseline: archived item; split_upper: mixed bins separated, no losses
    # on incomplete paths. Low, bar and fixed are amounts to subtract from it.
    if not old:
        assert not upper
    assert 0 <= low <= bar <= unknown * (1 + 1e-10)
    return dict(
        orbit=o,
        belt=b,
        mode=m,
        d=d,
        source=n,
        old=old,
        split_upper=upper,
        secondary=secondary,
        change_from_archive_pct=100 * ((upper - old) - bar) / old if old else None,
        change_high_only_pct=100 * (low - bar) / (upper - low) if upper > low else None,
        uncorrected=unknown,
        beyond=beyond,
        low=low,
        bar=bar,
        fixed=fixed,
        error=error,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path, help="12 M2 projects before MT3 splitting")
    parser.add_argument("gl4", type=Path)
    parser.add_argument("barashenkov", type=Path, help="Unmodified v11.3.2 G4BarashenkovData.hh")
    parser.add_argument("output", type=Path)
    opt = parser.parse_args()
    if not __debug__:
        parser.error("Validation requires assertions; do not use -O.")
    basis = MissionGL4.load(opt.gl4, BASIS_SHA)
    raw = opt.barashenkov.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BAR_SHA:
        raise ValueError("Wrong Geant4 input hash")
    energy = extract(raw, "e3") * 1000
    sigma = extract(raw, "al_p_in") / 1000
    assert np.interp(200.0, energy, sigma) == 0.404
    assert xs.energy_mev[-1] == 200 and xs.sigma_barn[-1] == 0.36612
    high = primitive(energy[energy >= 200], sigma[energy >= 200])
    rows = []
    hashes = {}
    for orbit in ("GEO", "HEO", "LEO"):
        for belt in ("8", "9"):
            for mode in ("cumulative", "peak"):
                file = opt.projects / f"{orbit}_{belt}_{mode}_out.json"
                rows.extend(replay(file, basis, energy, high, hashes))
    assert len(rows) == 240
    write_new_json_report(
        opt.output,
        dict(
            normative_export_allowed=False,
            scope="primary sensitivity only; GL4 secondary unchanged",
            rows=rows,
            baseline_sha256=hashes,
            bar_sha256=BAR_SHA,
            gl4_sha256=BASIS_SHA,
        ),
    )
