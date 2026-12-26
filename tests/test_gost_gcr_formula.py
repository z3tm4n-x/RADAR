"""GOST R 25645.150-2025: main directional spectrum, without OST NEK or AKL."""

from hashlib import sha256
from math import inf, nan, nextafter, sqrt

import pytest

from radar.gcr.components import (
    GostGcrSolarState,
    GostWolfVersion,
    gost_main_gcr_differential_flux_directional_m2_s_sr_gev,
)
from radar.gcr.parameters import get_gost_gcr_ion_parameters


def _table_2(z: int) -> tuple[float, float]:
    # gamma, alpha; the Li–B row must not extend to carbon.
    if z == 1:
        return 2.80, 3.60
    if z == 2:
        return 2.77, 3.12
    return (3.06, 4.00) if z <= 5 else (2.70, 3.60)


def test_gost_gcr_composition_and_indices() -> None:
    ions = sorted(get_gost_gcr_ion_parameters().values(), key=lambda p: p.z)
    assert [p.z for p in ions] == list(range(1, 93))
    assert {p.z for p in ions if p.c == 0} == {84, 85, 86, 87, 88, 89, 91}
    # Pin all audited Table 1 inputs without duplicating the table (standards_review.md).
    rows = "".join(f"{p.z} {p.symbol} {p.mass_number} {p.c}\n" for p in ions)
    assert sha256(rows.encode("ascii")).hexdigest() == (
        "8b5af78bc300b6341d233e36907529cbdd67a71ff13f70b48f6b20ee428e20db"
    )
    for ion in ions:
        assert (ion.gamma, ion.alpha) == _table_2(ion.z), ion.symbol


@pytest.mark.parametrize("symbol", ("H", "C", "Po"))
@pytest.mark.parametrize("energy", (nan, inf, -1.0, 0.0, nextafter(0.01, 0.0), nextafter(100.0, inf)))
def test_gost_main_rejects_extrapolation_even_for_zero_normalization(
    symbol: str, energy: float,
) -> None:
    with pytest.raises(ValueError, match="GOST main GCR"):
        gost_main_gcr_differential_flux_directional_m2_s_sr_gev(
            kinetic_energy_gev_per_nucleon=energy,
            parameters=get_gost_gcr_ion_parameters()[symbol],
            solar_state=GostGcrSolarState(wolf_number=50.0),
        )


@pytest.mark.parametrize("energy", [0.01, 0.03, 0.1, 0.3, 1.0, 10.0, 100.0])
@pytest.mark.parametrize("wolf", [0.0, 50.0, 150.0])
@pytest.mark.parametrize(("version", "slope"), [("1.0", 0.0062), ("2.0", 0.0044)])
def test_gost_gcr_main_against_sections_5_9_to_5_15(
    energy: float, wolf: float, version: GostWolfVersion, slope: float,
) -> None:
    # GeV per nucleon. Do not use shared kinematics or fitted model parameters.
    momentum = sqrt(energy * (energy + 2 * 0.938))
    beta = momentum / (energy + 0.938)
    rho = 0.379 + slope * wolf
    state = GostGcrSolarState(wolf_number=wolf, wolf_version=version)
    for ion in get_gost_gcr_ion_parameters().values():
        actual = gost_main_gcr_differential_flux_directional_m2_s_sr_gev(
            kinetic_energy_gev_per_nucleon=energy, parameters=ion, solar_state=state,
        )
        if ion.c == 0:
            assert actual == 0.0, ion.symbol
            continue
        gamma, alpha = _table_2(ion.z)
        ratio = ion.mass_number / ion.z
        rigidity = momentum * ratio
        expected = (
            ion.c * beta ** (alpha - 1) * rigidity ** (-gamma)
            * (1 + rho / rigidity) ** (-4.5) * ratio
        )
        # The default absolute tolerance would hide errors in the high-energy tails.
        assert actual == pytest.approx(expected, rel=1e-14, abs=0), ion.symbol
