"""Reproduce the Appendix K comparison inputs, without reading K or applying Al.

Run from the checkout with PYTHONPATH=src, SPACEPY=outputs:
python -B -m scripts.run_k_ae8 --output outputs/validation/k46_ae8.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from math import isclose
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar.core.products import SpectrumProduct
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.types import (
    AssessmentMode,
    OrbitType,
    Particle,
    RadiationProductKind,
    SpectrumLocation,
    SpectrumOrdinateBasis,
)
from radar.core.units import Unit
from radar.data.integrity import validate_normative_resource_integrity
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel, _State
from radar.erb.model import ERB_WOLF_DATASET_REF, ErbIntegralSpectrum, ErbModelInput
from radar.erb.resources import ERB_RADBELT_RESOURCE_NAMES
from radar.report_io import write_new_json_report
from radar.shielding.mission_grids import mission_source_models

ORBITS = {
    "LEO": OrbitConfig.circular(400.0, 60.0),
    "GEO": OrbitConfig.circular(36000.0, 0.0),
    "HEO": OrbitConfig(OrbitType.ELLIPTIC, 600.0, 40000.0, 63.0, 0.0),
}
MISSION = MissionConfig(launch_year=2026, lifetime_years=10)
SECONDS = MISSION.lifetime_years * ERB_SECONDS_PER_YEAR
PROFILE = MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN
Row = dict[str, Any]


def _curve(products: list[SpectrumProduct], integral: ErbIntegralSpectrum) -> Row:
    (s,) = (p.spectrum for p in products if p.kind is RadiationProductKind.MISSION_FLUENCE)
    if (
        s.location is not SpectrumLocation.ON_ORBIT
        or s.shielding is not None
        or s.assessment_mode is not AssessmentMode.CUMULATIVE
        or s.mission_duration_s != SECONDS
        or s.ordinate_basis is not SpectrumOrdinateBasis.BIN_AVERAGE
        or s.x_unit is not Unit.MEV
        or s.y_unit is not Unit.DIFFERENTIAL_FLUENCE
        or s.particle != integral.particle
        or s.bin_edges != integral.energies_mev
    ):
        raise ValueError("Expected matched on-orbit ten-year differential and integral bins.")
    info = dict(s.transformation_chain[-1].parameters)
    unavailable = tuple(
        int(i) for i in info.get("radbelt_unavailable_bins_zero_based", "").split(",") if i
    )
    regular = tuple(map(float, info["radbelt_regular_time_fractions"].split(",")))
    if len(regular) != len(s.x):
        raise ValueError("Missing channel support metadata.")
    # Native integral thresholds are mean rates. The differential product is
    # already a mission fluence. Inversions are explicitly masked, never abs().
    gt = integral.integral_flux_gt_e
    for i, density in enumerate(s.y):
        delta = gt[i] - gt[i + 1]
        if (delta < 0) != (i in unavailable) or not isclose(
            density * (s.bin_edges[i + 1] - s.bin_edges[i]),
            max(0.0, delta) * SECONDS,
            rel_tol=1e-12,
        ):
            raise ValueError("Integral thresholds and differential fluence disagree.")
    return {
        "fluence": s.y,
        "integral_gt": tuple(v * SECONDS for v in gt),
        "unavailable_bins": unavailable,
        "trace_support": info["radbelt_trace_support"],
        "map_support": info["radbelt_map_support"],
        "required_maps": info["radbelt_required_maps"].split(","),
        "joint_time_fraction": float(info["radbelt_joint_time_fraction"]),
        "regular_time_fractions": regular,
        "incomplete_reasons": s.incomplete_reasons,
    }


@dataclass(frozen=True)
class _PhaseCapture(McIlwainAe8Ap8ErbModel):
    """Observe the actual orbit reduction. Do not retrace or reweight the orbit."""

    curves: dict[str, Row] = field(default_factory=dict, init=False, compare=False)
    fractions: set[float] = field(default_factory=set, init=False, compare=False)
    eccentric: bool = False

    def _products(
        self,
        particle: Particle,
        prefix: str,
        edges: tuple[float, ...],
        low: _State,
        high: _State,
        peak_state: _State,
        weight: float,
        seconds: float,
        common: tuple[tuple[str, str], ...],
        weights: NDArray[np.float64] | None,
    ) -> tuple[list[SpectrumProduct], ErbIntegralSpectrum]:
        # Circular true/mean anomaly grids coincide and have uniform weights.
        if (self.eccentric and weights is None) or seconds != SECONDS or not 0 <= weight <= 1:
            raise ValueError("Expected refined Kepler weights for the selected mission.")
        self.fractions.add(weight)
        reduce = super()._products
        args = (particle, prefix, edges, low, high, peak_state)
        result = reduce(*args, weight, seconds, common, weights)
        curve = _curve(*result)
        (s,) = (p.spectrum for p in result[0] if p.kind is RadiationProductKind.MISSION_FLUENCE)
        curve.update(edges_mev=edges, centers_mev=s.x)
        for label, fraction in (("min", 0.0), ("max", 1.0)):
            curve[label] = _curve(*reduce(*args, fraction, seconds, common, weights))
        # Mix thresholds before taking signed differences, not clipped bins.
        for value, low_gt, high_gt in zip(
            curve["integral_gt"],
            curve["min"]["integral_gt"],
            curve["max"]["integral_gt"],
            strict=True,
        ):
            if not isclose(value, (1 - weight) * low_gt + weight * high_gt, rel_tol=1e-12):
                raise ValueError("Phase mixture differs from the native RADBELT result.")
        self.curves[particle.value] = curve
        return result


def _model(orbit: OrbitConfig) -> tuple[CalculationConfig, _PhaseCapture]:
    cfg = CalculationConfig(
        mission=MISSION, orbit=orbit, kp=3, methodology=MethodologyConfig(profile=PROFILE)
    )
    _, _, reference = mission_source_models(cfg)
    if not isinstance(reference, McIlwainAe8Ap8ErbModel):
        raise ValueError("Expected the historical AE8/AP8 McIlwain profile.")
    return cfg, _PhaseCapture(
        anomaly_samples=reference.anomaly_samples,
        node_samples=reference.node_samples,
        solar_activity=reference.solar_activity,
        peak_rounds=reference.peak_rounds,
        true_anomaly=reference.true_anomaly,
        eccentric=orbit.perigee_altitude_km != orbit.apogee_altitude_km,
    )


def _case(name: str) -> tuple[str, float, Row]:
    orbit = ORBITS[name]
    cfg, model = _model(orbit)
    print(f"{name}: {model.anomaly_samples}x{model.node_samples}", flush=True)
    result = model.calculate(ErbModelInput(cfg, model.solar_activity))
    if set(model.curves) != {"proton", "electron"} or len(model.fractions) != 1:
        raise ValueError("Partial Appendix K case.")
    print(f"{name}: complete", flush=True)
    return (
        name,
        next(iter(model.fractions)),
        {
            "orbit": asdict(orbit),
            "metadata": dict(result.method_metadata),
            **model.curves,
        },
    )


def run(workers: int = 1) -> Row:
    cases = {}
    fractions = set()
    resources = (*ERB_RADBELT_RESOURCE_NAMES.values(), ERB_WOLF_DATASET_REF)
    pins = {k: validate_normative_resource_integrity(k).sha256 for k in resources}
    if workers == 1:
        rows = list(map(_case, ORBITS))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_case, ORBITS))
    for name, fraction, case in rows:
        fractions.add(fraction)
        cases[name] = case
    (weight,) = fractions
    return {
        "schema": "radar.k46.ae8.v1",
        "normative_export_allowed": False,
        "profile": PROFILE.value,
        "version": _PhaseCapture.version,
        "resources_sha256": pins,
        "mission": asdict(MISSION),
        "duration_s": SECONDS,
        "solar_fraction_max": weight,
        "kp": 3,
        "kp_used_by_historical_fields": False,
        "location": "on_orbit",
        "angular_basis": "omnidirectional_4pi",
        "fluence_unit": Unit.DIFFERENTIAL_FLUENCE.value,
        "integral_gt_unit": Unit.INTEGRAL_FLUENCE.value,
        "ordinate_basis": "bin_average",
        "diagnostics": [
            "MIN/MAX: separate full-duration solar-state scenarios, not local peaks or confidence limits.",
            "Integral fluence above each edge; no extrapolation beyond the last bin.",
            "Missing traces keep their original weight. Zeros at unsupported energies do not establish absence.",
            "Unavailable bins are zero-based placeholders for increasing integral thresholds.",
        ],
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/validation/k46_ae8.json"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    path = args.output
    if path.exists():
        raise FileExistsError(path)
    write_new_json_report(path, run(args.workers))


if __name__ == "__main__":
    main()
