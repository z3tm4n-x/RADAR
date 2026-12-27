"""COSRAD proton diagnostics before Al. Run with python -m scripts.check_cosrad_incident46.

The archive prints three significant digits. Re-evaluate the OST models at
the log-grid hypothesis E_i=10**(i/10) AND the printed abscissae in support.
Do not interpolate spectra. A constant cutoff plateau is a hypothesis, not a
replacement for RADAR's rigidity-dependent geomagnetic penetration.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import replace
from hashlib import sha256
import json
from math import floor, isfinite, log10
from pathlib import Path
from statistics import median
from typing import Any

from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.types import Particle, SpectrumLocation
from radar.core.units import Unit
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.geomagnetic.ost import ost_earth_shadow_factor
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.physics.ost_rigidity import proton_kinetic_energy_to_rigidity_gv as rigidity
from radar.report_io import write_new_json_report
from radar.pipelines.gcr import _apply_normative_source_domain_contract
from radar.sep.model import SepModelInput, OstSepModel
from radar.shielding.mission_grids import mission_grids
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation import source_grid_matrix as matrix
from radar.validation.cosrad_gcr_text import CosradGcrScenario, parse_cosrad_gcr_text
from scripts.compare_cosrad_cutoff import CutoffTable, parse_cutoff

ROOT = Path(__file__).resolve().parents[1] / "outputs"
ARCHIVES = {
    35786: ROOT / "cosrad_reference_20261030/capture_002_equatorial",
    1600: ROOT / "cosrad_1600_20261214",
}
# The other GEO files are from different runs. Never compare their SEP columns.
PINS = {
    (35786, "gfn"): "209a0ada58ce5a444868283bd86b2e42e71474412fec99fde34d83277c38f372",
    (35786, "gfxm"): "caf2f458aa90a8aea72552c8dbd15b0599189d9d49a145ba594ff637ed537341",
    (1600, "gfn"): "95e66edebf4b76b5ab7528b7fabf4a6b9400f1ce9ae5b1cd79817de2121e979f",
    (1600, "gfxm"): "555728c473ece2e1799c186263bbaf23be9eff933652eac526a135aef16d5927",
    (1600, "sfn"): "5f3c85df0c3153d582816b63928b86a52c827bc314baf4922d3acb4d3a39eda9",
    (1600, "sfxm"): "65e1d2296f32f5a1d8cafdb80795280e1af9f5025d69543d3cdf3474e0aad388",
}
CUTOFF_PINS = {
    35786: "be15a4753c72852d68436d72aa10767b216845b312312233d3051d6440c39632",
    1600: "f0bb16018077f885328e49c39106c395ebb468248bdcba34582648bb0f2ce240",
}
Curve = tuple[tuple[float, ...], tuple[float, ...]]
Row = dict[str, Any]


def _hydrogen(km: int, name: str) -> Curve:
    data = (ARCHIVES[km] / f"{name}.txt").read_bytes()
    if sha256(data).hexdigest() != PINS[km, name]:
        raise ValueError(f"Different capture: {km} km {name}")
    peak = name.endswith("fxm")
    if name.startswith("g"):
        gcr = parse_cosrad_gcr_text(data)
        if gcr.scenario != CosradGcrScenario(1, 1, "even", "mean", km, km, 0, 0) or (
            gcr.statistic != ("maximal_peak_flux_per_second" if peak else "fluence")
        ):
            raise ValueError("Unexpected GCR orbit, solar phase or statistic")
        return gcr.energies_mev_per_nucleon, gcr.values_for_atomic_number(1)

    lines = [line.strip() for line in data.decode("ascii").splitlines()]
    if (
        len(lines) != 12 + 42
        or lines[:11]
        != [
            "Apogee =  1600 km.",
            "Perigee =  1600 km.",
            "Inclination = 0.0 deg.",
            "Argument of perigee = 0.0 deg.",
            "Start = 1 year",
            "Flight time = 1 year(s)",
            "Probability = 0.100",
            "Solar cycle - mean",
            "SEP SPECTRUM in orbit",
            "Maximal peak FLUX [particles/(MeV/nuclon*cm2*s)]"
            if peak
            else "FLUENCE [particles/(MeV/nuclon*cm2)]",
            "1 col. - Energy [MeV/nuclon]",
        ]
        or lines[11].split()[:3] != ["2-29", "col.", "1H*******"]
    ):
        raise ValueError("Unexpected SEP header or dimensions")
    rows = [tuple(map(float, line.split())) for line in lines[12:]]
    if any(len(r) != 29 or any(not isfinite(v) or v < 0 for v in r) for r in rows):
        raise ValueError("Invalid SEP channel")
    x = tuple(r[0] for r in rows)
    if x[0] <= 0 or any(a >= b for a, b in zip(x, x[1:])):
        raise ValueError("Invalid SEP energy axis")
    return x, tuple(r[1] for r in rows)


def _cutoff(km: int) -> CutoffTable:
    table = parse_cutoff((ARCHIVES[km] / "cutoff.txt").read_bytes(), expected_inclination_deg=0)
    if table.source_sha256 != CUTOFF_PINS[km] or table.orbit != OrbitConfig.circular(
        altitude_km=km, inclination_deg=0
    ):
        raise ValueError(f"Different cutoff capture at {km} km")
    return table


def _zone(table: CutoffTable, gv: float) -> tuple[str, float | None]:
    """Linear in R only as a diagnostic; flat and zero regions need no interpolation."""
    x, y = table.rigidity_grid.values_gv, table.values
    if gv < x[0] or gv > x[-1]:
        return "outside", None
    i = bisect_left(x, gv)
    if x[i] == gv:
        value = y[i]
    else:
        value = y[i - 1] + (y[i] - y[i - 1]) * (gv - x[i - 1]) / (x[i] - x[i - 1])
    return ("blocked" if value == 0 else "plateau" if value == y[-1] else "transition"), value


def _grid(
    base: tuple[float, ...], labels: tuple[float, ...]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    nominal = tuple(10 ** (i / 10) for i in range(len(labels)))
    if (
        not labels
        or tuple(float(f"{e:.2e}") for e in nominal) != labels
        or nominal[0] < base[0]
        or nominal[-1] > base[-1]
    ):
        raise ValueError("Unrecognised COSRAD energy labels or unsupported log grid")
    # 1.26E4 is rounded up from the hypothesised last SEP node. The
    # printed-energy cross-check must never extend the production domain.
    printed = {e for e in labels if base[0] <= e <= base[-1]}
    return tuple(sorted(set(base) | set(nominal) | printed)), nominal


def _range(values: list[float]) -> Row | None:
    if not values:
        return None
    return dict(n=len(values), minimum=min(values), median=median(values), maximum=max(values))


def _peak_ratio(low: Curve, high: Curve, plateau_ratio: float) -> Row:
    """Intersect all per-channel ratio intervals under half-last-digit rounding."""
    if not low[0] or low[0] != high[0] or len(low[0]) != len(low[1]) or min(*low[1], *high[1]) <= 0:
        raise ValueError("Expected paired positive GCR peaks")

    def half(v: float) -> float:
        return 0.005 * 10.0 ** floor(log10(v))

    pairs = list(zip(low[1], high[1], strict=True))
    lo = max((a - half(a)) / (b + half(b)) for a, b in pairs)
    hi = min((a + half(a)) / (b - half(b)) for a, b in pairs)
    shadow = ost_earth_shadow_factor(1600) / ost_earth_shadow_factor(35786)
    return dict(
        ratio=_range([a / b for a, b in pairs]),
        lower=lo,
        upper=hi,
        common_multiplier_possible=lo <= hi,
        cutoff_plateau_ratio=plateau_ratio,
        consistent_with_plateaus=lo <= plateau_ratio <= hi,
        radar_geometric_ratio=shadow,
        consistent_with_radar_geometry=lo <= shadow <= hi,
    )


def _summary(rows: list[Row]) -> Row:
    result = {}
    for zone in ("all", "blocked", "transition", "plateau", "outside"):
        subset = [r for r in rows if zone == "all" or r["zone"] == zone]
        if not subset:
            continue
        result[zone] = dict(
            n=len(subset),
            cosrad_zeros=sum(r["cosrad"] == 0 for r in subset),
            radar_zeros=sum(r["radar"] == 0 for r in subset),
            cosrad_only=sum(r["cosrad"] > 0 and r["radar"] == 0 for r in subset),
            radar_only=sum(r["radar"] > 0 and r["cosrad"] == 0 for r in subset),
            cosrad_over_positive={
                k: _range([r["cosrad"] / r[k] for r in subset if r["cosrad"] and r[k]])
                for k in (
                    "radar",
                    "outside_magnetosphere",
                    "plateau_only",
                    "linear_cutoff",
                    "printed_energy_radar",
                    "printed_energy_outside",
                )
            },
        )
    return result


def check() -> Row:
    captured = {key: _hydrogen(*key) for key in PINS}
    cutoff = {km: _cutoff(km) for km in ARCHIVES}
    config = CalculationConfig(
        mission=MissionConfig(launch_year=2009, lifetime_years=1, sep_exceedance_probability=0.1),
        orbit=OrbitConfig.circular(altitude_km=35786, inclination_deg=0),
        methodology=MethodologyConfig(profile=MethodologyProfile.OST_134_1044_2007),
        kp=3,
    )
    solar = build_calculation_solar_activity(config)
    if {(m.cycle_number, m.cycle_year) for m in solar.months} != {(24, 1)}:
        raise ValueError("Wrong model anchor for the first year of an even cycle")
    grids = mission_grids(2)
    gcr_nodes, gcr_nominal = _grid(grids.gcr_base, captured[35786, "gfn"][0])
    sep_nodes, sep_nominal = _grid(grids.sep_proton, captured[1600, "sfn"][0])
    sep, gcr, _ = source_model_instances_for_pipeline_config(
        config,
        sep_energy_grid_mev=sep_nodes,
        sep_hze_energy_grid_mev_per_nucleon=grids.sep_hze,
        gcr_energy_grid_mev_per_nucleon=gcr_nodes,
    )
    if not isinstance(gcr, OstGcrModel) or not isinstance(sep, OstSepModel):
        raise ValueError("Expected OST sources")
    result, _ = _apply_normative_source_domain_contract(
        replace(gcr, lag_boundary_grid=True).calculate(GcrModelInput(config.mission, solar)),
        model_family=gcr.metadata.model_family,
    )
    products = (*result.products, *sep.calculate(SepModelInput(config.mission)).products)
    outside = matrix._index(matrix._selected(products))
    rows: list[Row] = []
    summary = {}
    for km in ARCHIVES:
        orbit = OrbitConfig.circular(altitude_km=km, inclination_deg=0)
        spectra = matrix._index(matrix._on_orbit(products, replace(config, orbit=orbit))[0])
        for src in ("gcr",) if km == 35786 else ("gcr", "sep"):
            nominal = gcr_nominal if src == "gcr" else sep_nominal
            labels = captured[35786 if src == "gcr" else 1600, src[0] + "fn"][0]
            for mode, suffix, unit in (
                ("cumulative", "fn", Unit.DIFFERENTIAL_FLUENCE),
                ("peak", "fxm", Unit.DIFFERENTIAL_FLUX),
            ):
                key = f"{src}:{mode}:1"
                s = spectra[key].spectrum
                before = outside[key].spectrum
                if (
                    s.location != SpectrumLocation.ON_ORBIT
                    or s.particle != Particle.PROTON
                    or s.x_unit != Unit.MEV
                    or s.y_unit != unit
                    or s.bin_edges is not None
                    or before.location != SpectrumLocation.OUTSIDE_MAGNETOSPHERE
                    or before.x != s.x
                    or before.y_unit != unit
                    or before.x_unit != Unit.MEV
                    or s.quantity != before.quantity
                    or before.bin_edges is not None
                ):
                    raise ValueError("Unexpected RADAR orbit spectrum or units")
                ref = captured[km, src[0] + suffix]
                if ref[0] != labels:
                    raise ValueError("Unpaired archived energy labels")
                series: list[Row] = []
                index = {x: i for i, x in enumerate(s.x)}
                for label, energy, observed in zip(labels, nominal, ref[1], strict=True):
                    i = index[energy]
                    incident = before.y[i]
                    zone, factor = _zone(cutoff[km], rigidity(energy))
                    if not (0 <= s.y[i] <= incident and incident > 0):
                        raise ValueError("Invalid source or proton transmission")
                    j = index.get(label)
                    series.append(
                        dict(
                            km=km,
                            source=src,
                            mode=mode,
                            mev=label,
                            nominal_mev=energy,
                            rigidity_gv=rigidity(energy),
                            zone=zone,
                            unit=unit,
                            radar=s.y[i],
                            outside_magnetosphere=incident,
                            radar_access=s.y[i] / incident,
                            cosrad=observed,
                            cutoff_linear_factor=factor,
                            linear_cutoff=incident * factor if factor is not None else None,
                            plateau_only=incident * cutoff[km].values[-1],
                            printed_energy_radar=s.y[j] if j is not None else None,
                            printed_energy_outside=before.y[j] if j is not None else None,
                        )
                    )
                summary[f"{km}:{src}:{mode}"] = _summary(series)
                rows.extend(series)
    # Divide out the unknown GCR source using COSRAD alone. Only use finite
    # tabulated rigidities where GEO is fully open apart from the plateau.
    geo = captured[35786, "gfn"][1]
    cross = []
    for i, (energy, low, high) in enumerate(
        zip(gcr_nominal, captured[1600, "gfn"][1], geo, strict=True)
    ):
        gv = rigidity(energy)
        zone, factor = _zone(cutoff[1600], gv)
        if zone == "outside" or _zone(cutoff[35786], gv)[0] != "plateau" or not high:
            continue
        cross.append(
            dict(
                mev=captured[35786, "gfn"][0][i],
                zone=zone,
                nominal_mev=energy,
                implied_access=low / high * cutoff[35786].values[-1],
                linear_cutoff_factor=factor,
            )
        )
    return dict(
        role="diagnostic_only",
        energy_hypothesis="10**(index/10), not proven",
        gcr_fluence_1600_relative_to_open_geo=cross,
        gcr_peak_1600_over_35786=_peak_ratio(
            captured[1600, "gfxm"],
            captured[35786, "gfxm"],
            cutoff[1600].values[-1] / cutoff[35786].values[-1],
        ),
        summary=summary,
        rows=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = check()
    if args.output is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        write_new_json_report(args.output, report)
