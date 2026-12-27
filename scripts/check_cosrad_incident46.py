"""Reproduce the two archived pre-Al proton comparisons; no COSRAD execution."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.types import Particle, SpectrumLocation
from radar.core.units import Unit
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.pipelines.gcr import _apply_normative_source_domain_contract
from radar.sep.model import SepModelInput, OstSepModel
from radar.shielding.mission_grids import mission_grids
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation import source_grid_matrix as matrix
from radar.validation.cosrad_gcr_text import CosradGcrScenario, parse_cosrad_gcr_text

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
Curve = tuple[tuple[float, ...], tuple[float, ...]]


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


def _at(curve: Curve, energy: float) -> float:
    # One common sample modulo roundoff; no interpolation or nearest neighbour.
    (value,) = (v for x, v in zip(*curve, strict=True) if isclose(x, energy, rel_tol=1e-12))
    return value


def main() -> None:
    captured = {key: _hydrogen(*key) for key in PINS}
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
    sep, gcr, _ = source_model_instances_for_pipeline_config(
        config,
        sep_energy_grid_mev=grids.sep_proton,
        sep_hze_energy_grid_mev_per_nucleon=grids.sep_hze,
        gcr_energy_grid_mev_per_nucleon=grids.gcr_base,
    )
    if not isinstance(gcr, OstGcrModel) or not isinstance(sep, OstSepModel):
        raise ValueError("Expected OST sources")
    result, _ = _apply_normative_source_domain_contract(
        replace(gcr, lag_boundary_grid=True).calculate(GcrModelInput(config.mission, solar)),
        model_family=gcr.metadata.model_family,
    )
    products = (*result.products, *sep.calculate(SepModelInput(config.mission)).products)
    rows = []
    for km in ARCHIVES:
        orbit = OrbitConfig.circular(altitude_km=km, inclination_deg=0)
        spectra = matrix._index(matrix._on_orbit(products, replace(config, orbit=orbit))[0])
        for src in ("gcr",) if km == 35786 else ("gcr", "sep"):
            for mode, suffix, unit in (
                ("cumulative", "fn", Unit.DIFFERENTIAL_FLUENCE),
                ("peak", "fxm", Unit.DIFFERENTIAL_FLUX),
            ):
                s = spectra[f"{src}:{mode}:1"].spectrum
                if (
                    s.location != SpectrumLocation.ON_ORBIT
                    or s.particle != Particle.PROTON
                    or s.x_unit != Unit.MEV
                    or s.y_unit != unit
                    or s.bin_edges is not None
                    or len(s.x) != (193 if src == "gcr" else 165)
                ):
                    raise ValueError("Unexpected RADAR orbit spectrum or units")
                ref = captured[km, src[0] + suffix]
                for energy in (100, 10000):
                    rows.append(
                        dict(
                            km=km,
                            source=src,
                            mode=mode,
                            mev=energy,
                            unit=unit,
                            radar=_at((s.x, s.y), energy),
                            cosrad=_at(ref, energy),
                        )
                    )
    print(json.dumps(dict(role="diagnostic_only", rows=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
