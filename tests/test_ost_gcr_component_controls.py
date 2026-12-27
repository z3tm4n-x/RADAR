"""Stage 4.2: isolate OST Appendix V components before any mission or orbit operator."""

from math import exp, log, log1p, pi, sqrt

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import AngularBasis, SpectrumCompleteness
from radar.core.units import Unit
from radar.gcr.components import (
    OstGcrSolarState,
    ost_akl_differential_flux_omnidirectional_cm2_s_mev_per_nucleon,
)
from radar.gcr.parameters import get_ost_akl_parameters, get_ost_gcr_ion_parameters
from radar.gcr.source_spectra import (
    OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON,
    OST_NEK_HE_BC_INCOMPLETE_REASON,
    calculate_ost_gcr_source_spectra_outside_magnetosphere,
)
from radar.validation.nek_he_bc_validation import calculate_nek_he_bc_candidate_grid

_ENERGIES = (10.0, 30.0, 100.0, 300.0)
_STATE = OstGcrSolarState(
    wolf_current=60.0, wolf_lagged=50.0, wolf_min=10.0, wolf_max=100.0,
    cycle_number=24, after_polarity_reversal=True,
)


def _check_units_and_version(spectrum: Spectrum1D, *, proton: bool = False) -> None:
    assert spectrum.model_reference is not None
    assert spectrum.model_reference.version == "ost_134_1044_2007_change_2_appendix_v_v8"
    assert spectrum.transformation_chain[0].version == spectrum.model_reference.version
    assert spectrum.angular_basis is AngularBasis.OMNIDIRECTIONAL_4PI
    assert spectrum.x_unit is (Unit.MEV if proton else Unit.MEV_PER_NUCLEON)
    assert spectrum.y_unit is (
        Unit.DIFFERENTIAL_FLUX if proton else Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
    )


def test_v1_rigidity_density_to_energy_density_all_species() -> None:
    """Use the tabulated coefficients as inputs; independently compute dR/dE and units."""
    energies = (*_ENERGIES, 1000.0, 10_000.0, 100_000.0)
    source = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=energies, solar_state=_STATE,
        nek_wolf_number=50.0, akl_years_from_cycle_start=2.0,
    )
    ions = get_ost_gcr_ion_parameters()
    assert len(source.ions) == len(ions) == 92
    r0 = 0.28 * 50**0.09 + 0.0004 * 50**1.45
    drift = (50 / 90)**2.7 - 1  # Even cycle after polarity reversal.
    for ion in source.ions:
        p = ions[ion.symbol]
        _check_units_and_version(ion.main, proton=p.z == 1)
        for spectrum in (ion.main, ion.total):
            assert dict(spectrum.transformation_chain[0].parameters)["ost_v2_v3_rest_energy_mev"] == "938"
        assert ion.main.completeness is SpectrumCompleteness.COMPLETE
        assert ion.main.x == energies
        for energy, actual in zip(energies, ion.main.y, strict=True):
            if p.c == 0:
                assert actual == 0.0
                continue
            # V.2–V.3: the model specifies E0 = 0.938 GeV per nucleon.
            kinetic, mass = energy / 1000, 0.938
            momentum = sqrt(kinetic * (kinetic + 2 * mass))
            beta = momentum / (kinetic + mass)
            rigidity = momentum * p.mass_number / p.z
            arg = beta * rigidity / r0
            delta = 5.5 + 1.13 * drift * arg * exp(-arg)
            log_density = (
                log(p.c) + p.alpha * log(beta) - p.gamma * log(rigidity)
                - delta * log1p(r0 / rigidity**1.15)
            )
            dr_de = (kinetic + mass) / momentum * p.mass_number / p.z
            expected = 4 * pi * exp(log_density) * dr_de / 10_000 / 1000
            assert actual == pytest.approx(expected, rel=3e-14, abs=0), (ion.symbol, energy)


@pytest.mark.parametrize("wolf", (0.0, 50.0, 107.4, 147.5, 150.0))
def test_v10_helium_uses_engineering_candidate_without_angular_conversion(wolf: float) -> None:
    points = calculate_nek_he_bc_candidate_grid(wolf_numbers=(wolf,))
    nek = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=_ENERGIES, solar_state=_STATE,
        nek_wolf_number=wolf, akl_years_from_cycle_start=2.0, symbols=("He",),
    ).ion("He").nek
    _check_units_and_version(nek)
    assert nek.completeness is SpectrumCompleteness.INCOMPLETE
    assert OST_NEK_HE_BC_INCOMPLETE_REASON in nek.incomplete_reasons
    for point, energy, actual in zip(points, _ENERGIES, nek.y, strict=True):
        assert point.energy_mev_per_nucleon == energy
        common = log(0.036) - 2.45 * log(energy)
        printed = exp(common + 0.066 * wolf)
        alternative = exp(common + 0.0066 * wolf)
        assert point.ost_printed_flux == pytest.approx(printed, rel=1e-14, abs=0)
        assert point.engineering_alternative_flux == pytest.approx(alternative, rel=1e-14, abs=0)
        assert actual == pytest.approx(alternative, rel=1e-14, abs=0)


_AKL = {"He": 1.2e-3, "C": 4.6e-6, "N": 4.6e-5, "O": 2.4e-4, "Ne": 2.4e-5, "Ar": 4.6e-7}
_CROSSING = (0.15 / 4.5e-5)**(1 / 4.6)


@pytest.mark.parametrize(
    ("years", "effective"),
    ((0., 0.), (2., 2.), (5.5, 5.5), (6., 5.), (9., 2.), (11., 0.), (20., 2.)),
)
def test_v13_absolute_akl_and_engineering_phase(years: float, effective: float) -> None:
    """Pin the engineering choice: omnidirectional per MeV/nucleon, no cut at 30."""
    source = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=_ENERGIES, solar_state=_STATE,
        nek_wolf_number=50.0, akl_years_from_cycle_start=years, symbols=tuple(_AKL),
    )
    for symbol, coefficient in _AKL.items():
        akl = source.ion(symbol).akl
        _check_units_and_version(akl)
        assert akl.completeness is SpectrumCompleteness.INCOMPLETE
        assert OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON not in akl.incomplete_reasons
        for energy, actual in zip(_ENERGIES, akl.y, strict=True):
            exponent = -0.08 * effective**2.5 - (0.15 - 4.5e-5 * effective**4.6) * energy
            expected = coefficient * exp(exponent)
            assert expected > 0
            assert actual == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize("years", (_CROSSING - 1e-6, _CROSSING + 1e-6))
def test_v13_raw_formula_guard_is_still_available_for_diagnostics(years: float) -> None:
    for symbol, parameters in get_ost_akl_parameters().items():
        for energy in _ENERGIES:
            actual = ost_akl_differential_flux_omnidirectional_cm2_s_mev_per_nucleon(
                kinetic_energy_mev_per_nucleon=energy,
                parameters=parameters,
                years_from_cycle_start=years,
            )
            exponent = -0.08 * years**2.5 - (0.15 - 4.5e-5 * years**4.6) * energy
            expected = 0.0 if years > _CROSSING else _AKL[symbol] * exp(exponent)
            assert actual == pytest.approx(expected, rel=1e-14, abs=0)
