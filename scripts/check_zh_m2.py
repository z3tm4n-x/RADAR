"""M2 diagnostic: independent time bins vs the coincident-month GCR and fixed SEP paths.

Source generation is shared with RADAR. The orbit, shadow, disturbed cutoff,
accumulation of visible time and temporal aggregation below are independent.
No new model is selected by this script.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid  # type: ignore[import-untyped]
from scipy.interpolate import RegularGridInterpolator  # type: ignore[import-untyped]
from scipy.optimize import brentq  # type: ignore[import-untyped]

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as BASE
from radar.core.project import OrbitConfig
from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode
from radar.gcr.model import OstGcrModel
from radar.gcr.shielding import GcrProtonShieldingResult, calculate_gcr_proton_shielding_spectrum
from radar.geomagnetic.ost import OST_VERTICAL_CUTOFF_RIGIDITY_GV
from radar.geomagnetic.ost_mission import mission_access
from radar.report_io import write_new_json_report
from radar.shielding.mission_gl4 import MissionGL4
from radar.shielding.primary_transport import _source_integral, _source_support
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables
from radar.shielding.sep_proton import SepProtonShieldingResult, calculate_sep_proton_shielding_spectrum
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation import source_grid_matrix as matrix
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS,
    STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2,
    build_stage4_reference_config,
)
from scripts.validate_heo_orbit_sampling import SourceAccess, _rigidity_grid

Vec = NDArray[np.float64]
Row = dict[str, Any]
R = 6371.2
MONTH = 2629800.0
MONTHS = 60
TABLE = "8fe9e8f31736218aff7594420f3ce549b7b07a46c49ed256cd687bbd0850571b"


def reference_table() -> RegularGridInterpolator:
    # Rows 85..-85, columns 0..330, p. 121-122. The digest is from the PDF.
    values = np.asarray(OST_VERTICAL_CUTOFF_RIGIDITY_GV)
    text = " ".join(f"{x:.3f}" for x in values.flat)
    if values.shape != (35, 12) or sha256(text.encode()).hexdigest() != TABLE:
        raise ValueError("Table Zh.1 differs from the checked PDF.")
    return RegularGridInterpolator(
        (np.arange(-85, 86, 5), np.arange(0, 361, 30)),
        np.column_stack((values[::-1], values[::-1, 0])),
    )


def threshold(rc: Vec, hour: Vec, kp: int) -> Vec:
    """Zh.4-6. Clip in log space before exponentiation, with the Rc=0 limit."""
    u = np.pi / 12
    c = (
        (0.0768 * np.sin(u * (hour + 6.082)) + 0.0769) * kp**2
        + 2.3564 * np.sin(u * (hour + 5.785))
        + 3.5876
    )
    a = (
        (0.357 - 0.037 * np.sin(u * (hour - 5.844))) * kp
        + 6.073
        - 0.267 * np.sin(u * (hour - 5.198))
    )
    b = (
        (0.00177 + 0.0022 * np.sin(u * (hour - 6.448))) * kp
        + 0.0091 * np.sin(u * (hour - 6.390))
        - 0.30538
    )
    with np.errstate(divide="ignore"):
        exponent = a * rc**b - 1
    return np.asarray(rc / (1 + np.exp(np.minimum(exponent, np.log(1000 * (c - 1)))) / 1000))


def shadow(radius: Vec, printed: bool) -> Vec:
    """Visible sky by the angular radius of a sphere or literal empirical Zh.9."""
    eta = R / radius
    angle = np.arctan2(eta, (1 - eta) ** 2) if printed else np.arcsin(eta)
    return np.asarray(1 - np.sin(0.5 * angle) ** 2)


def cells(step: float, start: float, stop: float) -> tuple[NDArray[np.int64], Vec]:
    """A cell across two months keeps its global position but splits its weight."""
    indices = np.arange(math.floor(start / step), math.ceil(stop / step), dtype=np.int64)
    dt = np.minimum(stop, (indices + 1) * step) - np.maximum(start, indices * step)
    if np.min(dt) < 0 or not math.isclose(math.fsum(dt), stop - start, rel_tol=2e-13):
        raise ValueError("Month not covered.")
    return indices, dt


def visible(grid: Vec, cutoff: Vec, weights: Vec) -> Vec:
    """Deposit weight in the first strictly open channel, not at equality."""
    first = np.searchsorted(grid, cutoff.ravel(), side="right")
    w = np.broadcast_to(weights, cutoff.shape).ravel()
    return np.cumsum(np.bincount(first, weights=w, minlength=len(grid) + 1)[:-1])


def trajectory(
    orbit: OrbitConfig, nodes: Vec, steps: int, hours: int, kp: int = 3, *, months: int | None = None,
    uniform_only: bool = False,
) -> dict[str, Vec]:
    """D.1-10 via Cartesian coordinates and a bracketed Kepler solution."""
    if months is None:
        months = MONTHS
    if months < 1:
        raise ValueError("Expected a positive month count")
    a = R + 0.5 * (orbit.apogee_altitude_km + orbit.perigee_altitude_km)
    e = 1 - (R + orbit.perigee_altitude_km) / a
    inc = math.radians(orbit.inclination_deg)
    period = 2 * np.pi / math.sqrt(398600.4418 / a**3)
    drift = 413780 * (1 - e) / (a * (1 - e**2)) ** 2 / period
    ecc = np.array(
        [
            brentq(lambda z: z - e * math.sin(z) - m, 0.0, 2 * np.pi, xtol=1e-15)
            for m in np.arange(steps) * (2 * np.pi / steps)
        ]
    )
    x = a * (np.cos(ecc) - e)
    y = a * math.sqrt(1 - e * e) * np.sin(ecc)
    radius = a * (1 - e * np.cos(ecc))
    table = reference_table()
    keys = ("uniform",) if uniform_only else ("uniform", "printed", "clock0", "clock12")
    results = {k: np.zeros((months, len(nodes))) for k in keys}
    for m in range(months):
        j, dt = cells(period / steps, m * MONTH, (m + 1) * MONTH)
        t = j * (period / steps)
        p = j % steps
        w = (
            math.radians(orbit.argument_of_perigee_deg)
            + 0.5 * drift * (5 * math.cos(inc) ** 2 - 1) * t
        )
        omega = -(drift * math.cos(inc) + 7.2921159e-5) * t
        u = x[p] * np.cos(w) - y[p] * np.sin(w)
        v = x[p] * np.sin(w) + y[p] * np.cos(w)
        xy = (u + 1j * v * math.cos(inc)) * np.exp(1j * omega)
        lat = np.degrees(np.arctan2(v * math.sin(inc), np.abs(xy)))
        lon = np.angle(xy, deg=True) % 360
        rc = table((np.clip(lat, -85.0, 85.0), lon)) * ((R + 450) / radius[p]) ** 2
        wt = dt * shadow(radius[p], False) / MONTH
        if not uniform_only:
            wp = dt * shadow(radius[p], True) / MONTH
        for first in range(0, hours, 4):
            h = np.arange(first, min(first + 4, hours), dtype=np.float64)[:, None] * (24.0 / hours)
            cut = threshold(rc, h, kp)
            results["uniform"][m] += visible(nodes, cut, wt / hours)
            if not uniform_only:
                results["printed"][m] += visible(nodes, cut, wp / hours)
        if uniform_only:
            continue
        # Hypothetical mean-solar clock. Not a calibrated magnetic local time.
        for shift in (0, 12):
            h = (shift + t / 3600.0 + lon / 15.0) % 24.0
            results[f"clock{shift}"][m] = visible(nodes, threshold(rc, h, kp), wt)
    return results


def statistics(main: Vec, akl: Vec, p: Vec, q: Vec) -> tuple[Vec, Vec]:
    """Coincident within each model month, then maximum and time integral."""
    rate = main * p + akl * q
    return np.max(rate, axis=0), np.sum(rate, axis=0) * MONTH


def fixed_geo(nodes: Vec, hours: int) -> Vec:
    """Same height and clock ensemble, but station keeping at longitude zero."""
    radius = R + 35786.0
    rc = np.array([11.908 * ((R + 450.0) / radius) ** 2])
    cut = threshold(rc, np.arange(hours, dtype=np.float64) * 24 / hours, 3)
    return visible(nodes, cut, shadow(np.array([radius]), False) / hours)


def measure(x: Vec, baseline: Vec, alternative: Vec) -> Row:
    if any(not np.isfinite(y).all() or np.min(y) < 0 for y in (baseline, alternative)):
        raise ValueError("Invalid spectrum.")
    a, b = (float(trapezoid(y, x)) for y in (baseline, alternative))
    return dict(
        base=a,
        variant=b,
        change_pct=100 * (b - a) / a if a else None,
        paired_zero=a == b == 0,
        unpaired_zero=(a == 0) != (b == 0),
    )


def _protons_al(s: Spectrum1D, tables: ShieldingNormativeTables) -> Row:
    """Same finite-window transport as the mission pipeline, including secondaries."""
    out = {}
    result: GcrProtonShieldingResult | SepProtonShieldingResult
    for d in (0., *STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2):
        if s.source.value == "gcr":
            result = calculate_gcr_proton_shielding_spectrum(
                spectrum=s, tables=tables, thickness_g_cm2=d,
                proton_output_energy_centers_mev=BASE if d else None,
            )
        else:
            result = calculate_sep_proton_shielding_spectrum(
                spectrum=s, tables=tables, thickness_g_cm2=d,
            )
        if not d and (result.total.y != s.y or result.total.x != s.x or any(result.secondary.y)):
            raise ValueError("Nonidentity at zero Al.")
        values = {}
        for key in ("primary_survived", "secondary", "total"):
            p = getattr(result, key)
            if (p.y_unit != s.y_unit or p.quantity != s.quantity or p.assessment_mode != s.assessment_mode
                    or p.mission_duration_s != s.mission_duration_s or p.bin_edges != result.total.bin_edges
                    or p.transformation_chain[:len(s.transformation_chain)] != s.transformation_chain):
                raise ValueError("Lost Kp, time or energy trace after transport.")
            values[key] = _source_integral(p, *_source_support(p))
        if not np.allclose(result.total.y, np.add(result.primary_survived.y, result.secondary.y),
                           rtol=2e-13, atol=0):
            raise ValueError("Unbalanced proton channel.")
        out[str(d)] = dict(values, window_mev=_source_support(result.total),
                           channels=len(result.total.y))
    return out


def kp_sweep(gl4: MissionGL4 | None = None) -> Row:
    """Vary Kp alone. Check paired time statistics before Al on the working grid."""
    products = matrix._selected(matrix._source_products(2, gcr_lag_boundary_grid=True))
    matrix._assert_roster(products)
    tables = None
    if gl4 is not None:
        tables = replace(load_normative_shielding_tables(include_hze=False), mission_gl4=gl4)
        products = tuple(p for p in products if matrix._key(p).endswith(":1"))
    orbits: Row = {}
    for case in STAGE4_REFERENCE_SCENARIOS:
        config = build_stage4_reference_config(case, AssessmentMode.PEAK)
        if (config.mission.launch_year, config.mission.lifetime_years,
                config.mission.sep_exceedance_probability) != (2026, 5, 0.1):
            raise ValueError("Unexpected M2 reference mission.")
        cases: Row = {}
        for kp in range(10):
            print(case.name, "Kp", kp, flush=True)
            orbital, trace = matrix._on_orbit(products, replace(config, kp=kp))
            for source, operator in trace.items():
                policy = dict(operator["parameters"])
                expected = "full_mission_monthly" if source == "gcr" else "full_mission_fixed_source"
                if operator["kp"] != kp or policy["orbit_window_scope"] != expected:
                    raise ValueError(f"Unexpected {source} Kp or time policy")
            for item in orbital:
                step = item.spectrum.transformation_chain[-1]
                if step.name != "geomagnetic_penetration" or dict(step.parameters)["kp"] != str(kp):
                    raise ValueError("Spectrum lost Kp")
            if tables is None:
                matrix._assert_roster(orbital)
            elif len(orbital) != 4:
                raise ValueError("Missing GCR/SEP proton statistic.")
            indexed = matrix._index(orbital)
            integrals: Row = {}
            channels = nonzero = 0
            for key, product in indexed.items():
                s = product.spectrum
                if key.startswith("gcr:peak:"):
                    f = indexed[key.replace(":peak:", ":cumulative:")].spectrum
                    if s.x != f.x or f.mission_duration_s != MONTH * MONTHS:
                        raise ValueError(f"Incompatible fluence for {key}")
                    if np.any(np.asarray(f.y) > np.asarray(s.y) * f.mission_duration_s * (1 + 1e-12)):
                        raise ValueError(f"Mission mean exceeds maximum for {key}")
                    channels += len(f.y)
                    nonzero += int(np.count_nonzero(s.y))
                if key.endswith(":1"):
                    # Do not silently drop part of an interval at the threshold.
                    integrals[key] = {"upper_mev": s.x[-1], "above_mev": {
                        str(e): float(trapezoid(s.y[s.x.index(e):], s.x[s.x.index(e):]))
                        for e in (1, 10, 100)
                    }}
                    if tables is not None:
                        integrals[key]["after_al"] = _protons_al(s, tables)
            cases[str(kp)] = dict(protons=integrals, spectra=len(orbital),
                                  gcr_pairs=channels, gcr_positive_maxima=nonzero)
        orbits[case.name] = cases
    return dict(status="INCOMPLETE", normative_export_allowed=False, orbits=orbits,
                duration_s=MONTH * MONTHS, launch_year=2026, probability=0.1,
                gl4_sha256=gl4.fingerprint if gl4 else None,
                scope="Constant Kp; cm^-2 s^-1 or cm^-2. Incident integrals: trapezoids up to "
                      "last centre. Optional after_al proton sums: entire declared output window.")


def build(steps: int, hours: int) -> Row:
    products = matrix._selected(matrix._source_products(2, gcr_lag_boundary_grid=True))
    matrix._assert_roster(products)
    grid = _rigidity_grid(products, include_diagnostic_nodes=False)
    index = {x: j for j, x in enumerate(grid.values_gv)}
    base = build_stage4_reference_config(STAGE4_REFERENCE_SCENARIOS[0], AssessmentMode.PEAK)
    solar = build_calculation_solar_activity(base)
    if solar.mission_month_count != MONTHS or base.kp != 3 or base.mission.launch_year != 2026:
        raise ValueError("Unexpected M2 mission.")
    source = OstGcrModel(
        energy_grid_mev_per_nucleon=matrix.refine_grid(BASE, 2), lag_boundary_grid=True
    )
    plan = source._prepare_event_grid(solar)
    months = [source._source_spectra_for_month(solar, m, plan) for m in range(MONTHS)]
    results: Row = {}
    for case in STAGE4_REFERENCE_SCENARIOS:
        print(case.name, steps, hours, len(index), flush=True)
        pos = trajectory(case.orbit, np.asarray(grid.values_gv), steps, hours)
        means = {k: v.mean(axis=0) for k, v in pos.items()}
        variants = ["printed", "clock0", "clock12"]
        if case.name == "GEO":
            means["fixed_longitude"] = fixed_geo(np.asarray(grid.values_gv), hours)
            variants.append("fixed_longitude")
        for k, printed in (("uniform", False), ("printed", True)):
            prod = mission_access(
                case.orbit,
                grid,
                duration_s=MONTH * MONTHS,
                steps_per_orbit=steps,
                mlt_sample_count=hours,
                shadow="printed" if printed else "geometric",
            )
            if not np.allclose(means[k], prod, rtol=0, atol=1e-10):
                raise ValueError(f"{case.name} {k} access residual {max(abs(means[k] - prod))}")
            means["prod_" + k] = np.asarray(prod)
        production = {}
        if (steps, hours) == (120, 24):
            config = build_stage4_reference_config(case, AssessmentMode.PEAK)
            production = matrix._index(matrix._on_orbit(products, config)[0])
        checks = {}
        for product in products:
            key = matrix._key(product)
            s = product.spectrum
            x = np.asarray(s.x)
            acc = SourceAccess.prepare(product, index)
            baseline = np.asarray(acc.apply(tuple(means["prod_uniform"])))
            expected = baseline
            row = {
                k: measure(x, baseline, np.asarray(acc.apply(tuple(means[k])))) for k in variants
            }
            if key.startswith("gcr:"):
                assert s.species is not None
                ions = [v.ion(s.species.symbol) for v in months]
                if any(ion.total.x != s.x for ion in ions):
                    raise ValueError("Different energy grids")
                main = np.asarray([ion.main.y for ion in ions]) + np.asarray(
                    [ion.nek.y for ion in ions]
                )
                akl = np.asarray([ion.akl.y for ion in ions])
                if np.any(akl) and not acc.akl_indices:
                    raise ValueError("Missing second rigidity")
                i = list(acc.indices)
                j = list(acc.akl_indices or acc.indices)
                mode = 0 if s.assessment_mode is AssessmentMode.PEAK else 1
                fixed = means["prod_uniform"]
                control = statistics(main, akl, fixed[i], fixed[j])[mode]
                if not np.allclose(control, baseline, rtol=2e-12, atol=0):
                    raise ValueError(f"Fixed average disagreement: {key}")
                dynamic = statistics(main, akl, pos["uniform"][:, i], pos["uniform"][:, j])[mode]
                expected = dynamic
                row["monthly"] = measure(x, baseline, dynamic)
                if s.species.symbol == "H":
                    row["low"] = dict(
                        energy=float(x[0]),
                        base=float(baseline[0]),
                        variant=float(dynamic[0]),
                        access=pos["uniform"][:, i[0]].tolist(),
                    )
            if production:
                native = production[key].spectrum
                if native.x != s.x or native.y_unit != s.y_unit or native.quantity != s.quantity:
                    raise ValueError(f"Pipeline dimension disagreement: {key}")
                actual = np.asarray(native.y)
                nz = expected != 0
                residual = float(np.max(np.abs(actual[nz] / expected[nz] - 1), initial=0))
                if (not np.isfinite(actual).all() or np.any(actual[~nz] != 0) or residual > 1e-9):
                    raise ValueError(f"Pipeline disagreement: {case.name} {key} {residual}")
                row["pipeline_check"] = dict(channels=len(actual), nonzero=int(nz.sum()),
                                             max_relative_error=residual)
            checks[key] = row
        results[case.name] = dict(
            checks=checks,
            pipeline=len(production),
            residual={
                k: float(max(abs(means[k] - means["prod_" + k]))) for k in ("uniform", "printed")
            },
        )
    return dict(
        status="INCOMPLETE",
        normative_export_allowed=False,
        table_sha256=TABLE,
        steps=steps,
        hours=hours,
        rigidities=len(index),
        months=MONTHS,
        seconds_per_month=MONTH,
        orbits=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps", type=int, choices=(120, 240))
    cli.add_argument("--hours", type=int, choices=(24, 48))
    cli.add_argument("--kp-sweep", action="store_true",
                     help="Compare Kp=0..9 on the production grid only, before Al.")
    cli.add_argument("--proton-gl4", type=Path, help="With --kp-sweep, check protons before and after Al.")
    cli.add_argument("--gl4-sha256")
    cli.add_argument("--output", type=Path, required=True)
    opt = cli.parse_args()
    if opt.output.exists():
        cli.error("Choose a new report path.")
    if opt.kp_sweep and (opt.steps or opt.hours):
        cli.error("--kp-sweep uses the production grid; do not specify --hours or --steps.")
    if bool(opt.proton_gl4) != bool(opt.gl4_sha256) or (opt.proton_gl4 and not opt.kp_sweep):
        cli.error("--proton-gl4 and --gl4-sha256 require each other and --kp-sweep.")
    basis = MissionGL4.load(opt.proton_gl4, opt.gl4_sha256) if opt.proton_gl4 else None
    write_new_json_report(opt.output, kp_sweep(basis) if opt.kp_sweep else build(opt.steps or 120, opt.hours or 24))
