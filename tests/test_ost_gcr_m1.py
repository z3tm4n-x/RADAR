"""Short regressions from the independent OST external GCR audit."""

from math import exp

import pytest

from radar.core.project import MissionConfig
from radar.core.types import SolarActivityLevel
from radar.gcr import components, source_spectra
from radar.gcr.components import ost_akl_gamma
from radar.gcr.model import GostGcrModel, OstGcrModel, ost_gcr_solar_state_for_timeline_energy
from radar.gcr.source_spectra import OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON
from radar.solar_activity.model import build_mission_solar_activity
from radar.solar_activity.ost import ost_wolf_number_cycle_table
from scripts.check_ost_gcr_m1 import (
    CYCLES,
    IONS,
    check_tables,
    nek_coefficients,
    printed_nek_coefficients,
    reference,
)


def test_printed_v1_v2_v3() -> None:
    check_tables()
    assert printed_nek_coefficients(2) == (0.036, 0.066, 2.45, 0.0)
    assert nek_coefficients(2) == (0.036, 0.0066, 2.45, 0.0)
    for z in range(1, 29):
        if z != 2:
            assert nek_coefficients(z) == printed_nek_coefficients(z)


@pytest.mark.parametrize("model_type", (OstGcrModel, GostGcrModel))
def test_nek_and_akl_2026_to_2030_reach_all_60_months(
    model_type: type[OstGcrModel] | type[GostGcrModel],
) -> None:
    """The former guard silenced every month of this five-year mission."""
    solar = build_mission_solar_activity(
        MissionConfig(launch_year=2026, lifetime_years=5),
        ost_wolf_number_cycle_table(SolarActivityLevel.MEAN),
        2020,
        reference_cycle_number=25,
    )
    grid = (10.0, 30.0, 100.0, 300.0)
    ions = tuple(IONS[z - 1] for z in (2, 6, 7, 8, 10, 18))
    symbols = tuple(ion.symbol for ion in ions)
    model = model_type(energy_grid_mev_per_nucleon=grid, symbols=symbols, solar_activity=solar)
    for m in range(60):
        source = model._source_spectra_for_month(solar, m)
        for ion in ions:
            spectrum = source.ion(ion.symbol)
            akl = spectrum.akl
            assert akl.x == grid
            assert all(value > 0.0 for value in akl.y)
            refs = [reference(ion, e, 72 + m, 25, SolarActivityLevel.MEAN) for e in grid]
            assert akl.y == pytest.approx([r.akl for r in refs], rel=3e-13, abs=0)
            assert spectrum.nek.x == grid
            assert spectrum.nek.y == pytest.approx([r.nek for r in refs], rel=3e-13, abs=0)
            trace = dict(akl.transformation_chain[0].parameters)
            assert float(trace["ost_akl_years_from_cycle_start"]) == (72 + m + 0.5) / 12
            assert float(trace["ost_akl_effective_years"]) == pytest.approx((59.5 - m) / 12)
            assert float(trace["ost_akl_gamma"]) > 0


@pytest.mark.parametrize("level", tuple(CYCLES))
def test_all_ions_around_midcycle_and_former_gamma_switch(level: SolarActivityLevel) -> None:
    solar = build_mission_solar_activity(
        MissionConfig(launch_year=2025, lifetime_years=1, solar_activity_level=level),
        ost_wolf_number_cycle_table(level),
        2020,
        reference_cycle_number=25,
    )
    grid = (1.0, 10.0, 300.0, 1000.0, 100000.0)
    model = OstGcrModel(energy_grid_mev_per_nucleon=grid, solar_activity=solar)
    for m in (5, 6, 9, 10):  # June, July, October and November of year 6
        spectra = model._source_spectra_for_month(solar, m)
        for p, ion in zip(IONS, spectra.ions, strict=True):
            assert p.symbol == ion.symbol
            for j, energy in enumerate(grid):
                ref = reference(p, energy, 60 + m, 25, level)
                assert ion.main.y[j] == pytest.approx(ref.main, rel=3e-13, abs=0)
                assert ion.nek.y[j] == pytest.approx(ref.nek, rel=3e-13, abs=0)
                assert ion.akl.y[j] == pytest.approx(ref.akl, rel=3e-13, abs=0)
                assert ion.total.y[j] == pytest.approx(ref.total, rel=3e-13, abs=0)
            assert OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON not in ion.total.incomplete_reasons


def test_v13_at_sign_change_is_not_a_zero_flux_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    root = (0.15 / 0.000045) ** (1 / 4.6)
    assert ost_akl_gamma(root - 1e-9) > 0
    assert ost_akl_gamma(root + 1e-9) < 0
    # Avoid assuming that the rounded root produces exactly zero on every platform.
    assert 0.0012 * exp(-0.08 * root**2.5) > 0
    monkeypatch.setattr(components, "ost_akl_gamma", lambda t: 0.0)
    monkeypatch.setattr(source_spectra, "ost_akl_gamma", lambda t: 0.0)
    he = source_spectra.calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(1.0, 10.0),
        symbols=("He",),
        solar_state=components.OstGcrSolarState(60.0, 50.0, 10.0, 100.0, 24, True),
        nek_wolf_number=60.0,
        akl_years_from_cycle_start=root,
    ).ion("He")
    assert he.akl.y == (0.0, 0.0)
    assert OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON in he.total.incomplete_reasons


def test_si_march_2028_mass_shifts_lag_across_annual_step() -> None:
    level = SolarActivityLevel.MEAN
    solar = build_mission_solar_activity(
        MissionConfig(launch_year=2026, lifetime_years=5),
        ost_wolf_number_cycle_table(level),
        2020,
        reference_cycle_number=25,
    )
    si, e = IONS[13], 7.400828044922854
    current = reference(si, e, 98, 25, level)
    printed = reference(si, e, 98, 25, level, mass=938.0)
    assert current.delay < 14.5 < printed.delay
    assert (current.lagged_w, printed.lagged_w) == (55.1, 82.0)
    assert current.main / printed.main == pytest.approx(2.2896633983590664)
    state = ost_gcr_solar_state_for_timeline_energy(
        solar_activity=solar,
        mission_month_index=26,
        energy_mev_per_nucleon=e,
        mass_to_charge=28.1 / 14,
    )
    assert state.wolf_lagged == current.lagged_w
