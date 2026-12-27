"""Stage 4.6: independent Appendix B replay and a peak-to-fluence diagnostic.

Only for the pinned local captures. Never run COSRAD or change model policy.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from math import floor, log2, pi
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig
from radar.core.types import Particle, SpectrumLocation, SpectrumQuantity
from radar.core.units import Unit
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.report_io import write_new_json_report
from radar.sep.event_count import calculate_sep_expected_events
from radar.sep.model import OstSepModel, SepModelInput
from scripts.run_k_sep import ORBITS

Array = NDArray[np.float64]
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/radar/data/normative"
ARCHIVE = ROOT / "outputs/cosrad_reference_20261030"
# SHA-256 in order: orbit, cutoff, sfn, sfxm. Year of cycle, probability, directory.
CASES = {
    (1, 0.01, "04_HEO_P001_Y1"): "fdfde29935032747471c285ba58cdc168d5394358a39d7a2262c1b59769da98d",
    (1, 0.1, "05_HEO_P010_Y1"): "ee1ed4a201ec601c3b9eb4cc193a55f51376f8e24d5242887decd14e713fa9f4",
    (7, 0.01, "03_HEO_P001"): "ae944bd28adbaf4504cd3e2a930a7b8285f81f46d5c25e52470d40a478a89316",
    (7, 0.1, "02_HEO_P010"): "041ddd613135a35be272672f2bbc6d2f13fab741f03d64d6e87a7c69b25a7734",
    (7, 0.1, "01_GEO_P010"): "f3ccb0931dbbd76cffd6a25084db516bc9410b461316c056886ed7c6ccce332c",
}
DAT_PIN = "4d615c7c84b3c44de11c2a09af07f35b0980d409a6c794ed717355ec8c1a6cf5"
Q = (0.9, 0.75, 0.5, 0.25, 0.1, 0.01, 0.001)
ENERGY: Array = np.power(10.0, np.arange(42) / 10.0)


def _records(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _tables() -> tuple[Array, dict[str, Any]]:
    names = [f"{p}_{s}.dat" for s in ("fn", "fx") for p in ("D", "Ek", "g1", "g2")]
    raw = [(ARCHIVE / "run_K46" / name).read_bytes() for name in [*names, "tab_sep.dat"]]
    if sha256(b"".join(raw)).hexdigest() != DAT_PIN:
        raise ValueError("Unexpected COSRAD input tables")
    tables = np.stack([np.loadtxt(BytesIO(b)) for b in raw[:-1]])
    for t in tables:
        np.testing.assert_array_equal(t[0], [-2, *Q])
        np.testing.assert_array_equal(t[1:, 0], 2 ** np.arange(10))
    dat = tables[:, 1:, 1:]
    ost = np.full((8, 10, 7), np.nan)
    seen = set()
    for r in _records("sep_protons/ost_134_1044_2007_coefficients.csv"):
        n = int(r["n"])
        i = int(r["source_table"].split(".")[1]) - 1
        j, k = n.bit_length() - 1, Q.index(float(r["probability"]))
        if (i, j, k) in seen or n != 2**j or not 0 <= i < 8:
            raise ValueError("Duplicate or invalid OST node")
        seen.add((i, j, k))
        ost[i, j, k] = float(r["value"] or "nan")
    if len(seen) != ost.size:
        raise ValueError("Incomplete OST grid")
    missing = np.zeros_like(ost, dtype=bool)
    missing[:, 0, :2] = missing[:, 1, 0] = True
    np.testing.assert_array_equal(np.isnan(ost), missing)
    for i, t in enumerate(dat):
        for j, first in ((0, 2), (1, 1)):
            fill = 0 if i % 4 == 0 else t[j, first]
            np.testing.assert_array_equal(t[j, :first], fill)
    diff = np.argwhere(np.isfinite(ost) & (ost != dat))
    np.testing.assert_array_equal(diff, [[1, 0, 2]])
    np.testing.assert_array_equal([ost[1, 0, 2], dat[1, 0, 2]], [9.175, 9.715])
    ions = _records("sep_hze/ost_134_1044_2007_b9.csv")
    if [int(r["z"]) for r in ions] != list(range(2, 29)):
        raise ValueError("Unexpected B.9 order")
    fields = ("mass_number", "mass_to_charge", "relative_abundance")
    b9 = [[1.0, 1.0, 1.0]] + [[float(r[f]) for f in fields] for r in ions]
    np.testing.assert_array_equal(np.loadtxt(BytesIO(raw[-1])), b9)
    return ost.reshape(2, 4, 10, 7), dict(
        dat_sha256=DAT_PIN,
        filled=int(np.isfinite(ost).sum()),
        missing=int(np.isnan(ost).sum()),
        differences=[
            dict(file=names[i], n=2 ** int(j), q=Q[k], ost=ost[i, j, k], dat=dat[i, j, k])
            for i, j, k in diff
        ],
        b9_rows=len(b9),
    )


def _expected(start: int) -> float:
    rows = _records("ost_134_1044_2007/table_g_1_wolf_numbers.csv")
    # Full years. Point 12 repeats the next minimum, not a 12th independent year.
    annual = [float(r["mean_cycle_wolf_number"]) for r in rows]
    if len(annual) != 12 or annual[0] != annual[-1]:
        raise ValueError("Unexpected G.1 cycle")
    return 0.0135 * 12 * sum(annual[i % 11] for i in range(start - 1, start + 9))


def _source(start: int, q: float, n: float, orbit: str) -> Array:
    cfg = CalculationConfig(
        mission=MissionConfig(2019 + start, 10, sep_exceedance_probability=q),
        orbit=ORBITS[orbit],
        kp=3,
        methodology=MethodologyConfig(profile=MethodologyProfile.OST_134_1044_2007),
    )
    grid = tuple(map(float, ENERGY))
    model, _, _ = source_model_instances_for_pipeline_config(
        cfg,
        sep_energy_grid_mev=grid,
        sep_hze_energy_grid_mev_per_nucleon=None,
    )
    if not isinstance(model, OstSepModel):
        raise ValueError("Unexpected source")
    events = calculate_sep_expected_events(
        monthly_smoothed_wolf_numbers=model.monthly_smoothed_wolf_numbers,
        policy=model.event_count_policy,
    )
    np.testing.assert_allclose([events.months, events.expected_events], [120, n], rtol=1e-14)
    products = model.calculate(SepModelInput(cfg.mission)).products
    rows = []
    for quantity, unit in (
        (SpectrumQuantity.DIFFERENTIAL_FLUENCE, Unit.DIFFERENTIAL_FLUENCE),
        (SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX, Unit.DIFFERENTIAL_FLUX),
    ):
        (s,) = (
            p.spectrum
            for p in products
            if p.spectrum.quantity is quantity and p.spectrum.particle is Particle.PROTON
        )
        if (
            s.x != grid
            or s.location is not SpectrumLocation.OUTSIDE_MAGNETOSPHERE
            or s.y_unit is not unit
        ):
            raise ValueError("Not the expected external spectrum")
        rows.append(s.y)
    return np.array(rows)


def _external(tables: Array, q: float, log_n: float) -> Array:
    """Direct B.1 on a probability node. No call to the RADAR spectrum evaluator."""
    j = floor(log_n)
    a = log_n - j
    c = tables[:, :, j : j + 2, Q.index(q)] @ np.array([1 - a, a])
    d, knee, low, high = c.T[:, :, None]
    e = ENERGY
    shape = np.where(
        e < knee, (e / knee) ** -low, (e * (e + 1876) / (knee * (knee + 1876))) ** -high
    )
    return np.asarray(10**d * shape * np.array([[1.0], [4 * pi]]))


def _slopes(peak: Array) -> Array:
    """Positive high-energy exponents, excluding zero-abundance channels."""
    mask = ENERGY >= 25
    e = ENERGY[mask]
    valid = np.all(peak > 0, axis=0)
    if np.any(peak[:, ~valid] != 0) or not valid[0]:
        raise ValueError("Partially missing peak or absent proton column")
    return np.asarray(-np.polyfit(np.log(e * (e + 1876)), np.log(peak[mask][:, valid]), 1)[0])


def _effective_log_n(tables: Array, gamma: float) -> float:
    # Only the P=0.1 peak column is used. It is strictly decreasing, unlike P=0.01.
    g = tables[1, 3, :, Q.index(0.1)]
    if not (np.all(np.diff(g) < 0) and g[-1] <= gamma <= g[0]):
        raise ValueError("Ambiguous or out-of-range peak slope")
    return float(np.interp(gamma, g[::-1], np.arange(len(g))[::-1]))


def _error(model: Array, reference: Array) -> dict[str, float]:
    if not np.all(reference > 0):
        raise ValueError("Cannot score zero or missing reference")
    diff = 100 * np.abs(model / reference - 1)
    return dict(mean_abs_pct=float(diff.mean()), max_abs_pct=float(diff.max()))


def build() -> dict[str, Any]:
    tables, report = _tables()
    captures = {}
    geometry = set()
    for (year, q, key), pin in CASES.items():
        folder = ARCHIVE / ("capture_K46_" + key)
        raw = [(folder / (f + ".txt")).read_bytes() for f in ("orbit", "cutoff", "sfn", "sfxm")]
        if sha256(b"".join(raw)).hexdigest() != pin:
            raise ValueError(f"Different capture: {key}")
        if "HEO" in key:
            geometry.add(sha256(raw[0] + raw[1]).hexdigest())
        plateau = float(np.loadtxt(BytesIO(raw[1]), skiprows=6)[-1, 1])
        fn, fx = (np.loadtxt(BytesIO(b), skiprows=12) for b in raw[2:])
        for t in (fn, fx):
            np.testing.assert_array_equal(t[:, 0], [float(f"{e:.3g}") for e in ENERGY])
        slopes = _slopes(fx[:, 1:])
        if slopes.size != 25:
            raise ValueError("Expected H and 24 positive ion channels")
        captures[year, q, key] = (fn[:, 1], fx[:, 1], plateau, slopes)
    if len(geometry) != 1:
        raise ValueError("Cannot cancel different HEO orbit filters")
    weights = {
        y: _effective_log_n(tables, s[0])
        for (y, q, k), (_, _, _, s) in captures.items()
        if q == 0.1 and "HEO" in k
    }
    results = {}
    ratios = {}
    for (year, q, key), (fn, fx, plateau, slopes) in captures.items():
        n = _expected(year)
        default = _external(tables, q, log2(n))
        actual = _source(year, q, n, "HEO" if "HEO" in key else "GEO")
        np.testing.assert_allclose(actual, default, rtol=3e-14)
        j = floor(log2(n))
        linear = _external(tables, q, j + n / 2**j - 1)
        diagnostic = _external(tables, q, weights[year])
        b6 = slopes[1:] / slopes[0] ** 0.62
        results[key] = dict(
            n=n,
            table_weight=log2(n) - j,
            slope_log2_n=weights[year],
            slope_equivalent_n=2 ** weights[year],
            gamma2=slopes[0],
            external_fluence_10_mev=actual[0, 10],
            external_peak_10_mev=actual[1, 10],
            b6_min=b6.min(),
            b6_max=b6.max(),
            source_max_relative=float(np.max(abs(actual / default - 1))),
            peak_plateau=plateau,
            peak_default=_error(default[1] * plateau, fx),
            peak_diagnostic=_error(diagnostic[1] * plateau, fx),
        )
        if "HEO" in key:
            ratios[year, q] = (fn, np.stack((actual[0], linear[0], diagnostic[0])))
    scores = {}
    for year in (1, 7):
        a, lhs = ratios[year, 0.01]
        b, rhs = ratios[year, 0.1]
        scores[str(year)] = {
            label: _error(row, a / b)
            for label, row in zip(("standard", "linear_n", "from_peak"), lhs / rhs, strict=True)
        }
    # At 10 MeV both q columns stay below their knees. See the derivative bound
    # in the protocol: the maximum over a common mixing weight is at N=64.
    endpoints = {
        str(2**j): _external(tables, 0.01, j)[0, 10] / _external(tables, 0.1, j)[0, 10]
        for j in (6, 7)
    }
    numerator = ratios[7, 0.01][0][10]
    denominator = ratios[7, 0.1][0][10]
    control = dict(
        endpoints=endpoints,
        observed=numerator / denominator,
        observed_lower=(numerator - 5e7) / (denominator + 5e6),
    )
    return dict(inputs=report, cases=results, heo_fluence_q_ratio=scores, heo_year7_10_mev=control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_new_json_report(parser.parse_args().output, build())
