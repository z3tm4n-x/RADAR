"""Independent KN2012 checks in local pitch angle and kinetic energy."""

from math import asin, cos, degrees, exp, log, pi, radians, sin, sqrt

import numpy as np
import pytest
from scipy.integrate import quad  # type: ignore[import-untyped]

from radar.erb.kn2012 import directional_flux, omnidirectional_bins


def _cone(shell: float) -> float:
    return 132.0 / (1.0 + 6.0 * log(shell))


def _directional(energy: float, shell: float, pitch: float) -> float:
    critical = _cone(shell)
    if pitch <= critical:
        return 0.0
    spectrum = 1 / (50 + 0.1 * energy + 1600 * energy**2.8) + 1 / (
        110000 - 7100 * energy + 170 * energy**2
    )
    power = 2.85
    if shell <= 1.2:
        power -= (2.45 - 0.645 * shell**7.25) / energy ** (0.023 / (shell - 0.814))
    radial = exp(75 * (shell - 1) * (1.2 / shell) ** (0 if shell <= 1.2 else 3))
    chi = (90 - pitch) / (90 - critical)
    return float(spectrum * radial * sin(radians(pitch - chi * critical)) ** power)


def _omni(energy: float, shell: float, ratio: float) -> float:
    # Resolve the populated angular interval even if it is too narrow for
    # adaptive integration over the entire hemisphere to sample any particles.
    start = asin(sin(radians(_cone(shell))) * sqrt(ratio))

    def integrand(alpha: float) -> float:
        equatorial = degrees(asin(sin(alpha) / sqrt(ratio)))
        return _directional(energy, shell, equatorial) * sin(alpha)

    return float(4 * pi * quad(integrand, start, pi / 2, epsabs=0, epsrel=1e-8)[0])


@pytest.mark.parametrize("shell", [1.14, 1.2, 1.20001, 1.4])
@pytest.mark.parametrize("energy", [0.03, 1.0, 140.0])
def test_equatorial_pitch_degrees_and_loss_cone(energy: float, shell: float) -> None:
    critical = _cone(shell)
    for pitch in (0.0, critical - 0.01, critical):
        assert directional_flux(energy, shell, pitch) == 0.0
    for pitch in (critical + 0.01, 80.0, 90.0):
        assert directional_flux(energy, shell, pitch) == pytest.approx(
            _directional(energy, shell, pitch), rel=1e-8, abs=0
        )


def test_local_solid_angle_and_density_per_mev() -> None:
    narrow = (cos(radians(0.1)) / sin(radians(_cone(1.2)))) ** 2
    shells = (1.14, 1.2, 1.4, 1.14)
    ratios = (1.0, narrow, 1.35, 1.1)
    edges = (0.03, 0.2, 3.0, 27.0, 140.0)
    density = omnidirectional_bins(np.array(shells), np.array(ratios), edges)
    assert density.shape == (4, 4)
    assert np.all(density[-1] == 0.0)  # No local direction escapes the loss cone.
    for i in range(3):
        for k, (lo, hi) in enumerate(zip(edges, edges[1:])):
            integral = quad(_omni, lo, hi, args=(shells[i], ratios[i]), epsabs=0, epsrel=1e-8)[0]
            assert integral > 0
            assert density[i, k] == pytest.approx(integral / (hi - lo), rel=1e-5, abs=0)


def test_energy_integral_is_independent_of_requested_bin_width() -> None:
    shells = np.array([1.14, 1.2, 1.4])
    ratios = np.array([1.0, 1.1, 1.8])
    edges = tuple(np.geomspace(0.03, 140.0, 65))
    single = omnidirectional_bins(shells, ratios, (0.03, 140.0))
    refined = omnidirectional_bins(shells, ratios, edges)
    np.testing.assert_allclose(single[:, 0] * (140.0 - 0.03), refined @ np.diff(edges), rtol=1e-5)


@pytest.mark.parametrize(
    "energy,shell,pitch",
    [
        (0.029, 1.2, 0),
        (141, 1.2, 90),
        (1, 1.13, 80),
        (1, 1.41, 80),
        (1, 1.2, -1),
        (1, 1.2, 91),
        (1, np.nan, 90),
    ],
)
def test_invalid_directional_arguments(energy: float, shell: float, pitch: float) -> None:
    with pytest.raises(ValueError):
        directional_flux(energy, shell, pitch)


@pytest.mark.parametrize(
    "shell,ratio,edges",
    [
        ([1.13], [1], (1, 2)),
        ([1.2], [0.99], (1, 2)),
        ([1.2], [np.nan], (1, 2)),
        ([1.2], [1, 1], (1, 2)),
        ([[1.2]], [[1]], (1, 2)),
        ([1.2], [1], (1,)),
        ([1.2], [1], (0.02, 1)),
        ([1.2], [1], (1, 141)),
        ([1.2], [1], (1, 1)),
        ([1.2], [1], (2, 1)),
        ([1.2], [1], (1, np.nan)),
    ],
)
def test_invalid_bins(shell: object, ratio: object, edges: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        omnidirectional_bins(np.array(shell), np.array(ratio), edges)
