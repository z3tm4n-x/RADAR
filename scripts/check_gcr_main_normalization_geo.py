"""Replay the ordinary GCR chain on equatorial GEO; stdout JSON, no file writes.

The one-year scenario is aligned to the printed solar phase, not to an
observational calendar year in COSRAD. Use exactly the same invocation in
two checkouts to separate a source normalization change from transport.
"""
from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path

from radar.core.products import SpectrumProduct
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig, ShieldingConfig
from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationProductKind, SpectrumLocation, SpectrumQuantity
from radar.core.units import Unit
from radar.dose.inputs import select_proton_dose_inputs
from radar.pipelines.execution import calculate_gcr_pipeline_for_config
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.cosrad_gcr_text import CosradGcrTextTable, load_cosrad_gcr_text

_CAPTURE_002_GFN_SHA256 = "209a0ada58ce5a444868283bd86b2e42e71474412fec99fde34d83277c38f372"
_ENERGIES = (10.0, 100.0, 1_000.0, 10_000.0)


def _hydrogen(products: tuple[SpectrumProduct, ...], location: SpectrumLocation) -> Spectrum1D:
    selected = [
        p.spectrum for p in products
        if p.kind is RadiationProductKind.MISSION_FLUENCE
        and p.spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
        and p.spectrum.particle is Particle.PROTON
        and p.spectrum.location is location
        and p.spectrum.x_unit is Unit.MEV and p.spectrum.y_unit is Unit.DIFFERENTIAL_FLUENCE
    ]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one differential proton fluence at {location}.")
    return selected[0]


def _at(energy: float, spectrum: Spectrum1D) -> float:
    # Exact nodes modulo roundoff in the constructed logarithmic grid; never
    # interpolate or silently select the nearest point in a different grid.
    i, = (i for i, x in enumerate(spectrum.x) if isclose(x, energy, rel_tol=1e-12))
    return spectrum.y[i]


def _run(profile: MethodologyProfile, ref: CosradGcrTextTable | None) -> dict[str, object]:
    config = CalculationConfig(
        mission=MissionConfig(launch_year=2009, lifetime_years=1),
        orbit=OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0),
        shielding=ShieldingConfig((0.01,)), methodology=MethodologyConfig(profile=profile), kp=3,
    )
    phases = {(m.cycle_number, m.cycle_year) for m in build_calculation_solar_activity(config).months}
    if phases != {(24, 1)}:
        raise ValueError("RADAR scenario no longer represents year 1 of an even cycle.")
    result = calculate_gcr_pipeline_for_config(config)
    outside = _hydrogen(result.gcr_model_result.products, SpectrumLocation.OUTSIDE_MAGNETOSPHERE)
    orbit = _hydrogen(result.on_orbit_products, SpectrumLocation.ON_ORBIT)
    al = _hydrogen(select_proton_dose_inputs(result.shielded_products), SpectrumLocation.BEHIND_SHIELD)
    if al.shielding is None or al.shielding.areal_density_g_cm2 != 0.01:
        raise ValueError("Expected the requested aluminium shielding.")
    days = al.mission_duration_s / 86400 if al.mission_duration_s is not None else None
    if days != 365.25:
        raise ValueError("RADAR mission duration no longer matches this replay.")
    rows = []
    for e in _ENERGIES:
        outer, local, behind = (_at(e, s) for s in (outside, orbit, al))
        cosrad = None if ref is None else ref.values_for_atomic_number(1)[ref.energies_mev_per_nucleon.index(e)]
        rows.append({
            "energy_mev": e, "outside_fluence": outer, "orbit_fluence": local,
            "al_total_fluence": behind, "al_mean_per_day": behind / days,
            "orbit_over_outside": local / outer if outer else None,
            "cosrad_orbit_fluence": cosrad,
            "radar_orbit_over_cosrad": local / cosrad if cosrad else None,
        })
    return {
        "profile": profile.value, "gcr_model": result.gcr_model_result.model,
        "source_version": None if outside.model_reference is None else outside.model_reference.version,
        "represented_spectra": [
            {"location": s.location, "basis": s.ordinate_basis, "completeness": s.completeness}
            for s in (outside, orbit, al)
        ],
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cosrad-gfn", type=Path, help="Optional retained capture_002_equatorial/gfn.txt")
    args = parser.parse_args()
    ref = load_cosrad_gcr_text(args.cosrad_gfn) if args.cosrad_gfn else None
    if ref is not None and (ref.source_sha256 != _CAPTURE_002_GFN_SHA256 or ref.statistic != "fluence"):
        raise ValueError("COSRAD comparison requires the archived equatorial GFN capture, not another statistic/run.")
    report = {
        "role": "model_comparison_not_physical_or_normative_acceptance",
        "geo_km": 35786, "inclination_deg": 0, "al_g_cm2": 0.01, "kp": 3,
        "launch_year_model_anchor": 2009, "years": 1, "solar_cycle_level": "mean",
        "cosrad_gfn_sha256": None if ref is None else ref.source_sha256,
        "fluence_unit": "cm^-2 MeV^-1", "al_mean_per_day_unit": "cm^-2 MeV^-1 day^-1",
        "profiles": [_run(profile, ref) for profile in (
            MethodologyProfile.OST_134_1044_2007, MethodologyProfile.OST_WITH_GOST_GCR)],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
