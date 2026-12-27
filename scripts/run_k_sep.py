"""Evaluate the OST SEP source and orbit filters on the *printed* K.3 energies."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig, MethodologyConfig
from radar.core.types import OrbitType, SpectrumQuantity, Particle, SpectrumLocation
from radar.core.units import Unit
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.pipelines.sep_source_products import apply_ost_geomagnetic_penetration_to_sep_products
from radar.report_io import write_new_json_report
from radar.sep.event_count import calculate_sep_expected_events
from radar.sep.model import SepModelInput, OstSepModel

PIN = "3adeb45167e5d2ab59c39ba0bd86a314a990b56383cbe524effcec9feff2c1b2"
ROOT = Path("outputs/validation")
ORBITS = {
    "GEO": OrbitConfig.circular(36000, 0),
    "LEO51": OrbitConfig.circular(400, 51.6),
    "LEO98": OrbitConfig.circular(400, 98),
    **{
        k: OrbitConfig(OrbitType.ELLIPTIC, 600, 40000, 63, w)
        for k, w in (("HEO", 0), ("HEO45", 45), ("HEO90", 90))
    },
}


def load_k() -> dict[str, Any]:
    raw = (ROOT / "k46_ost.json").read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Unexpected OST K reference")
    refs: dict[str, Any] = json.loads(raw)["spectra"]
    return refs


def build() -> dict[str, Any]:
    tab = load_k()["sep"]
    x = tuple(tab["GEO"]["x"])
    if any(tuple(t["x"]) != x for t in tab.values()):
        raise ValueError("K.3 grids differ")
    config = CalculationConfig(
        mission=MissionConfig(2026, 10, sep_exceedance_probability=0.1),
        orbit=ORBITS["GEO"],
        kp=3,
        methodology=MethodologyConfig(profile=MethodologyProfile.OST_134_1044_2007),
    )
    sep, _, _ = source_model_instances_for_pipeline_config(
        config, sep_energy_grid_mev=x, sep_hze_energy_grid_mev_per_nucleon=None
    )
    if not isinstance(sep, OstSepModel):
        raise ValueError("Unexpected SEP model")
    products = sep.calculate(SepModelInput(config.mission)).products
    (fluence,) = (
        p
        for p in products
        if p.spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
        and p.spectrum.particle is Particle.PROTON
    )
    source = fluence.spectrum
    count = calculate_sep_expected_events(
        monthly_smoothed_wolf_numbers=sep.monthly_smoothed_wolf_numbers,
        policy=sep.event_count_policy,
    )
    if source.x != x or min(source.y) <= 0 or source.y_unit is not Unit.DIFFERENTIAL_FLUENCE:
        raise ValueError("Invalid source grid, time units or fluence")
    cases = {}
    for key, orbit in ORBITS.items():
        out = apply_ost_geomagnetic_penetration_to_sep_products(
            config=replace(config, orbit=orbit), products=(fluence,)
        )
        (p,) = out.products
        s = p.spectrum
        if (
            s.location is not SpectrumLocation.ON_ORBIT
            or s.x != x
            or s.y_unit != source.y_unit
            or s.shielding is not None
            or any(q < 0 or q > v for q, v in zip(s.y, source.y, strict=True))
        ):
            raise ValueError("Expected bounded incident fluence before shielding")
        y = tab[key]["y"]
        cases[key] = dict(
            y=s.y,
            access=[q / v for q, v in zip(s.y, source.y, strict=True)],
            implied_k_access=[q / v for q, v in zip(y, source.y, strict=True)],
            ratio=[q / v if v > 0 else None for q, v in zip(s.y, y, strict=True)],
        )
        print(key, [(x[i], round(s.y[i], 6), y[i]) for i in (0, 10, 20, 30, 40)], flush=True)
    return dict(
        reference=PIN,
        expected_events=count.expected_events,
        launch=2026,
        years=10,
        q=0.1,
        kp=3,
        unit=source.y_unit.value,
        x=x,
        external=source.y,
        cases=cases,
    )


if __name__ == "__main__":
    write_new_json_report(ROOT / "k46_sep.json", build())
