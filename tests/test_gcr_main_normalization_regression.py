"""Absolute source-flux regressions; no stopping, orbit or mission-time factors.

For OST main the reference is the public source builder from git snapshot
56f078d53a4605bd22b1ffeac5ac7c8ab2599760 (before the area-unit regression).
NEK controls use V.10–V.12 directly at W=7.1, Q(C)=6, evaluated with
55-digit Decimal arithmetic and no angular multiplier.
AKL uses V.13 directly at t=2 years, C(carbon)=4.6e-6, without 4*pi.
The GOST main controls use Tables 1–2 and sections 5.9–5.15 of
GOST R 25645.150-2025 (E0 = 0.938 GeV, alpha(C) = 3.60), not the old snapshots.
The H/OST values were also checked by a separate 55-digit Decimal
evaluation of Appendix V.1 with the historical m^-2 -> cm^-2 conversion.
These values check software history and units, not absolute physical accuracy.
"""

import pytest

from radar.core.types import AngularBasis, SpectrumLocation
from radar.core.units import Unit
from radar.gcr.components import GostGcrSolarState, OstGcrSolarState
from radar.gcr.source_spectra import (
    GcrSourceSpectra,
    calculate_gost_gcr_source_spectra_outside_magnetosphere,
    calculate_ost_gcr_source_spectra_outside_magnetosphere,
)

_ENERGIES = (10.0, 100.0, 1_000.0, 10_000.0)  # MeV (H), MeV/nucleon (C)


@pytest.fixture(scope="module", params=("ost", "gost"))
def source(request: pytest.FixtureRequest) -> tuple[str, GcrSourceSpectra]:
    if request.param == "ost":
        return "ost", calculate_ost_gcr_source_spectra_outside_magnetosphere(
            energy_grid_mev_per_nucleon=_ENERGIES,
            solar_state=OstGcrSolarState(
                wolf_current=7.1,
                wolf_lagged=11.7,
                wolf_min=7.1,
                wolf_max=110.0,
                cycle_number=24,
                after_polarity_reversal=False,
            ),
            nek_wolf_number=7.1,
            akl_years_from_cycle_start=2.0,
            symbols=("H", "C"),
        )
    return "gost", calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=_ENERGIES,
        solar_state=GostGcrSolarState(wolf_number=11.7, wolf_version="1.0"),
        nek_wolf_number=7.1,
        akl_years_from_cycle_start=2.0,
        symbols=("H", "C"),
    )


_MAIN = {
    ("ost", "H"): (
        3.374196793016378e-5,
        8.088043627663950e-4,
        1.006081698680728e-3,
        1.325407581661384e-5,
    ),
    ("ost", "C"): (
        3.312496817336634e-7,
        4.367245471061957e-6,
        2.959724796251224e-6,
        4.370795478326467e-8,
    ),
    ("gost", "H"): (
        6.074281032412336e-5,
        1.132875320168958e-3,
        1.3852471896549474e-3,
        2.5575597967051978e-5,
    ),
    ("gost", "C"): (
        5.388261298107438e-7,
        4.737130202197496e-6,
        2.956446866394076e-6,
        4.365554431663412e-8,
    ),
}
_NEK = {
    "H": (1.556071579913531e-5, 4.920730394783474e-9, 1.556071579913531e-12, 4.920730394783474e-16),
    "C": (1.262353534027481e-7, 1.7434554645158165e-10, 2.407912581392503e-13, 3.3256043057219774e-16),
}
_AKL = {
    "H": (0.0, 0.0, 0.0, 0.0),
    "C": (6.599581354001089e-7, 9.981518242726683e-13, 6.251709435529875e-71, 0.0),
}


@pytest.mark.parametrize("symbol", ("H", "C"))
def test_absolute_source_component_fluxes(
    source: tuple[str, GcrSourceSpectra],
    symbol: str,
) -> None:
    profile, spectra = source
    ion = spectra.ion(symbol)
    main, nek, akl = _MAIN[profile, symbol], _NEK[symbol], _AKL[symbol]
    for spectrum, expected in (
        (ion.main, main),
        (ion.nek, nek),
        (ion.akl, akl),
        (ion.total, tuple(a + b + c for a, b, c in zip(main, nek, akl, strict=True))),
    ):
        assert spectrum.x == _ENERGIES
        assert spectrum.location is SpectrumLocation.OUTSIDE_MAGNETOSPHERE
        assert spectrum.angular_basis is AngularBasis.OMNIDIRECTIONAL_4PI
        assert spectrum.x_unit is (Unit.MEV if symbol == "H" else Unit.MEV_PER_NUCLEON)
        assert spectrum.y_unit is (
            Unit.DIFFERENTIAL_FLUX if symbol == "H" else Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
        )
        # A nonzero absolute tolerance would hide the smallest protected controls.
        assert spectrum.y == pytest.approx(expected, rel=2e-12, abs=0)
