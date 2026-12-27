"""Appendix K AE8/AP8 diagnostics without an IRBEM installation."""

import numpy as np
import pytest

from radar.core.types import AssessmentMode, OrbitType, Particle
from radar.erb.mcilwain import _State
from scripts import run_k_ae8 as k


@pytest.mark.parametrize(
    ("name", "orbit_type", "perigee", "apogee", "inclination", "grid"),
    [
        ("LEO", OrbitType.CIRCULAR, 400, 400, 60, (384, 288)),
        ("GEO", OrbitType.CIRCULAR, 36000, 36000, 0, (96, 72)),
        ("HEO", OrbitType.ELLIPTIC, 600, 40000, 63, (384, 288)),
    ],
)
def test_k_scenario_is_not_the_five_year_validation_case(
    name: str,
    orbit_type: OrbitType,
    perigee: int,
    apogee: int,
    inclination: int,
    grid: tuple[int, int],
) -> None:
    cfg, model = k._model(k.ORBITS[name])
    assert cfg.assessment_mode is AssessmentMode.CUMULATIVE
    assert cfg.mission.launch_year == 2026 and cfg.mission.lifetime_years == 10
    assert cfg.kp == 3 and cfg.mission.solar_activity_level.value == "mean"
    assert cfg.orbit.orbit_type is orbit_type
    assert (cfg.orbit.perigee_altitude_km, cfg.orbit.apogee_altitude_km) == (perigee, apogee)
    assert cfg.orbit.inclination_deg == inclination and cfg.orbit.argument_of_perigee_deg == 0
    assert (model.anomaly_samples, model.node_samples) == grid
    assert model.true_anomaly and model.peak_rounds == 9
    assert model.eccentric == (name == "HEO")
    assert k.SECONDS == 315_576_000


def _state(gt: tuple[float, ...], *, missing: bool) -> _State:
    return _State(
        field="diagnostic",
        valid=np.array([True, not missing]),
        mean_gt=np.asarray(gt),
        peak=np.array([42.0, 100.0]),
        unavailable_peak_bins=(),
        rising_pairs=int(gt[1] > gt[0]),
        outside_last_row=0,
        flags=np.zeros((2, 2), dtype=np.uint8),
        regular_peak=np.array([42.0, 100.0]),
    )


@pytest.mark.parametrize(
    ("particle", "prefix"), [(Particle.PROTON, "AP8"), (Particle.ELECTRON, "AE8")]
)
def test_phases_are_separate_and_mixed_before_differencing(particle: Particle, prefix: str) -> None:
    model = k._PhaseCapture()
    low = _state((8.0, 10.0, 0.0), missing=True)
    high = _state((12.0, 2.0, 0.0), missing=False)
    products, integral = model._products(
        particle,
        prefix,
        (1.0, 3.0, 7.0),
        low,
        high,
        low,
        0.25,
        k.SECONDS,
        (),
        np.array([0.25, 0.75]),
    )
    curve = model.curves[particle.value]
    assert curve["edges_mev"] == integral.energies_mev
    assert curve["min"]["required_maps"] == [prefix + "MIN"]
    assert curve["max"]["required_maps"] == [prefix + "MAX"]
    assert curve["min"]["joint_time_fraction"] == curve["joint_time_fraction"] == 0.25
    assert curve["max"]["joint_time_fraction"] == 1
    # 75% * (8,10,0) + 25% * (12,2,0) gives (9,8,0), before
    # differencing. The native inversion of MIN must not turn into abs().
    assert curve["min"]["unavailable_bins"] == (0,)
    assert curve["min"]["fluence"] == (0, 2.5 * k.SECONDS)
    assert curve["max"]["fluence"] == (5 * k.SECONDS, 0.5 * k.SECONDS)
    assert curve["unavailable_bins"] == ()
    assert curve["integral_gt"] == (9 * k.SECONDS, 8 * k.SECONDS, 0)
    assert curve["fluence"] == (0.5 * k.SECONDS, 2 * k.SECONDS)
    assert k._curve(products, integral)["fluence"] == curve["fluence"]


def test_uniform_weights_are_the_circular_orbit_convention() -> None:
    model = k._PhaseCapture()
    s = _state((3.0, 2.0, 1.0), missing=True)
    model._products(Particle.PROTON, "AP8", (1.0, 3.0, 7.0), s, s, s, 0.25, k.SECONDS, (), None)
    assert model.curves["proton"]["joint_time_fraction"] == 0.5


def test_non_kepler_or_wrong_duration_cannot_be_exported() -> None:
    model = k._PhaseCapture(eccentric=True)
    s = _state((3.0, 2.0, 1.0), missing=False)
    for seconds, weights in ((k.SECONDS, None), (k.SECONDS / 2, np.array([0.5, 0.5]))):
        with pytest.raises(ValueError, match="Kepler"):
            model._products(
                Particle.PROTON, "AP8", (1.0, 3.0, 7.0), s, s, s, 0.25, seconds, (), weights
            )
