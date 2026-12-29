"""The OST proton axis is evaluated directly and never changes other species."""

from dataclasses import replace
from math import pi

import pytest

from radar.core.project import MissionConfig
from radar.gcr.components import ost_main_gcr_differential_flux_directional_m2_s_sr_gev
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.gcr.parameters import get_ost_gcr_ion_parameters
from radar.solar_activity.model import build_mission_solar_activity
from radar.solar_activity.ost import ost_wolf_number_cycle_table

BASE = (1.0, 30.0, 1000.0, 10.0**4.9)
PROTONS = (*BASE, 90_000.0, 100_000.0)


def test_static_proton_endpoint_uses_ost_formula_and_preserves_every_other_ion() -> None:
    model = OstGcrModel(energy_grid_mev_per_nucleon=BASE)
    original = model.calculate_source_spectra()
    updated = replace(model, proton_energy_grid_mev=PROTONS).calculate_source_spectra()
    for ion in original.ions:
        if ion.symbol != "H":
            assert updated.ion(ion.symbol) == ion

    proton = updated.ion("H")
    assert proton.total.x == PROTONS
    assert proton.total.y[:len(BASE)] == original.ion("H").total.y
    directional = ost_main_gcr_differential_flux_directional_m2_s_sr_gev(
        kinetic_energy_gev_per_nucleon=100.0,
        parameters=get_ost_gcr_ion_parameters()["H"],
        solar_state=model.solar_state,
    )
    assert proton.main.y[-1] == pytest.approx(4 * pi * 1e-7 * directional, rel=1e-14, abs=0)


@pytest.mark.parametrize("guards", [False, True])
def test_mixed_monthly_axes_match_separate_uniform_grid_runs(guards: bool) -> None:
    mission = MissionConfig(launch_year=2026, lifetime_years=1)
    solar = build_mission_solar_activity(
        mission, ost_wolf_number_cycle_table(mission.solar_activity_level),
        reference_start_year=2020, reference_cycle_number=25,
    )
    request = GcrModelInput(mission, solar)
    model = OstGcrModel(
        energy_grid_mev_per_nucleon=BASE, symbols=("He", "H", "Fe"), lag_boundary_grid=guards,
    )
    base = model.calculate(request)
    full = replace(model, energy_grid_mev_per_nucleon=PROTONS).calculate(request)
    mixed = replace(model, proton_energy_grid_mev=PROTONS).calculate(request)
    for actual, old, extended in zip(mixed.products, base.products, full.products, strict=True):
        species = actual.spectrum.species
        assert species is not None
        assert actual == (extended if species.symbol == "H" else old)


@pytest.mark.parametrize("guards", [False, True])
@pytest.mark.parametrize("grid", [(), (2.0, 1.0), (1.0, float("inf")), (0.0, 1.0)])
def test_invalid_proton_axis_never_falls_back_to_common_grid(
    guards: bool, grid: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError):
        OstGcrModel(proton_energy_grid_mev=grid, lag_boundary_grid=guards)
