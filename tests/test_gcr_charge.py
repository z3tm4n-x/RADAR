"""Appendix Zh: access is applied to simultaneous charge components, not maxima."""

from dataclasses import replace
from math import fsum, sqrt

import pytest

from radar.core.products import SpectrumProduct
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig
from radar.core.spectrum_ops import integrate_differential_spectrum_finite_upper_bound
from radar.core.types import SpectrumCompleteness, SpectrumLocation
from radar.gcr.model import GcrModelInput, GostGcrModel, OstGcrModel
from radar.gcr.parameters import get_ost_akl_parameters
from radar.gcr.penetration import (
    apply_gcr_penetration_to_products,
    apply_ost_geomagnetic_penetration_to_gcr_products,
    gcr_akl_mass_to_charge,
    gcr_rigidity_grid_for_products,
    gcr_values_with_access,
)
from radar.geomagnetic.penetration import PenetrationFunction
from radar.geomagnetic.ost_mission import monthly_access
from radar.solar_activity.model import build_mission_solar_activity
from radar.solar_activity.ost import ost_wolf_number_cycle_table

_IONS = {
    "He": (2, 4.0, 4),
    "C": (6, 12.0, 12),
    "N": (7, 14.0, 14),
    "O": (8, 16.0, 16),
    "Ne": (10, 20.2, 20),
    "Ar": (18, 39.9, 40),
}


@pytest.mark.parametrize("model_type", [OstGcrModel, GostGcrModel])
def test_zh2_proton_grid_uses_model_rest_energy(
    model_type: type[OstGcrModel] | type[GostGcrModel],
) -> None:
    energies = (10., 100., 1000.)
    model = model_type(energy_grid_mev_per_nucleon=energies, symbols=("H",))
    source = model.calculate(GcrModelInput(MissionConfig(launch_year=2026, lifetime_years=1)))
    grid = gcr_rigidity_grid_for_products(source.products)
    expected = tuple(sqrt(e * (e + 2 * 938.0)) / 1000 for e in energies)
    assert grid.values_gv == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize("model_type", [OstGcrModel, GostGcrModel])
def test_access_then_monthly_sum_then_peak_or_fluence(
    model_type: type[OstGcrModel] | type[GostGcrModel],
) -> None:
    assert set(_IONS) == set(get_ost_akl_parameters())
    mission = MissionConfig(launch_year=2026, lifetime_years=5)
    solar = build_mission_solar_activity(
        mission=mission, cycle_table=ost_wolf_number_cycle_table(mission.solar_activity_level),
        reference_start_year=2020, reference_cycle_number=25,
    )
    model = model_type(
        energy_grid_mev_per_nucleon=(1., 10., 30., 100.), symbols=tuple(_IONS),
        solar_activity=solar,
    )
    source = model.calculate(GcrModelInput(mission, solar))
    grid = gcr_rigidity_grid_for_products(source.products)
    access = PenetrationFunction(
        grid, tuple(r / (1 + r) for r in grid.values_gv), "test_access",
        incomplete_reasons=("diagnostic access",),
    )
    orbit = apply_gcr_penetration_to_products(products=source.products, penetration=access)
    months = [model._source_spectra_for_month(solar, m) for m in range(60)]
    distinct_peaks = False
    for k, (symbol, (z, mass, akl_mass)) in enumerate(_IONS.items()):
        group = orbit[6*k:6*k+6]
        ions = [month.ion(symbol) for month in months]
        expected: list[list[float]] = [[], [], []]
        for i, energy in enumerate(ions[0].total.x):
            # Zh.2 applies the same 938 MeV to both charge states.
            momentum = sqrt(energy**2 + 2 * energy * 938.0)
            r = (mass / z) * momentum / 1000
            rq = akl_mass * momentum / 1000
            assert r in grid.values_gv and rq in grid.values_gv
            ordinary, anomalous = [], []
            for ion in ions:
                # Below the GOST main domain the total is partial, not extrapolated.
                main = ion.main.y[ion.main.x.index(energy)] if energy in ion.main.x else 0.
                ordinary.append((main + ion.nek.y[i]) * r / (1 + r))
                anomalous.append(ion.akl.y[i] * rq / (1 + rq))
            rates = [x + y for x, y in zip(ordinary, anomalous, strict=True)]
            distinct_peaks |= max(ordinary) + max(anomalous) > 1.01 * max(rates)
            expected[0].append(sum(rates) / 60)
            expected[1].append(max(rates))
            expected[2].append(sum(rates) * 365.25 * 86400 / 12)

        for j, values in enumerate(expected):
            before = source.products[6*k+2*j].spectrum
            spectrum = group[2*j].spectrum
            assert spectrum.y == pytest.approx(values, rel=2e-13, abs=0)
            assert spectrum.location is SpectrumLocation.ON_ORBIT
            assert spectrum.species == before.species
            assert spectrum.species is not None and spectrum.species.atomic_number == z
            assert spectrum.y_unit is before.y_unit
            assert spectrum.completeness is SpectrumCompleteness.INCOMPLETE
            assert "diagnostic access" in spectrum.incomplete_reasons
            assert set(before.incomplete_reasons).issubset(spectrum.incomplete_reasons)
            trace = dict(spectrum.transformation_chain[-1].parameters)
            assert trace["akl_ionic_charge_e"] == "1"
            assert float(trace["akl_mass_to_charge"]) == akl_mass
            assert float(trace["main_nek_mass_to_charge"]) == mass / z
            assert trace["time_multiplier"] == "none"
            integral = integrate_differential_spectrum_finite_upper_bound(
                energies=spectrum.x, differential_values=tuple(values),
                upper_energy_bound=spectrum.x[-1], context="charge test",
            )
            assert group[2*j+1].spectrum.y == pytest.approx(integral, rel=2e-12, abs=0)
    assert distinct_peaks, "test must distinguish max(sum) from sum(max)"


def test_static_charge_separation_and_missing_history() -> None:
    model = OstGcrModel(energy_grid_mev_per_nucleon=(1., 10.), symbols=("O", "Fe"))
    src = model.calculate(GcrModelInput(MissionConfig(launch_year=2026, lifetime_years=2)))
    peak, fluence, iron = src.products[2], src.products[4], src.products[8]
    akl = model.calculate_source_spectra().ion("O").akl.y
    assert gcr_values_with_access(peak, (0., 0.), (1., 1.)) == akl
    assert gcr_values_with_access(fluence, (0., 0.), (1., 1.)) == pytest.approx(
        tuple(value * 2 * 365.25 * 86400 for value in akl)
    )
    assert gcr_akl_mass_to_charge(iron) is None
    assert gcr_values_with_access(iron, (1., 1.)) == iron.spectrum.y
    with pytest.raises(ValueError, match="own geomagnetic access"):
        gcr_values_with_access(peak, (1., 1.))
    stripped = SpectrumProduct(peak.kind, peak.spectrum)
    with pytest.raises(ValueError, match="simultaneous charge history"):
        gcr_rigidity_grid_for_products((stripped,))


@pytest.mark.parametrize("kind", [OstGcrModel, GostGcrModel])
@pytest.mark.parametrize("kp", [0, 9])
def test_time_resolved_protons_and_both_charges_use_the_same_month(kind, kp):
    mission = MissionConfig(launch_year=2026, lifetime_years=1)
    cfg = CalculationConfig(mission=mission, orbit=OrbitConfig.circular(35786., 0.), kp=kp)
    solar = build_mission_solar_activity(
        mission=mission, cycle_table=ost_wolf_number_cycle_table(mission.solar_activity_level),
        reference_start_year=2020, reference_cycle_number=25,
    )
    model = kind(symbols=("H", "O"), energy_grid_mev_per_nucleon=(1., 10., 30., 100.))
    products = model.calculate(GcrModelInput(mission, solar)).products
    result = apply_ost_geomagnetic_penetration_to_gcr_products(config=cfg, products=products)
    assert result.penetration.kp == kp
    grid = result.rigidity_grid
    access = monthly_access(cfg.orbit, grid, duration_s=31557600., months=12, kp=kp)
    states = [model._source_spectra_for_month(solar, m) for m in range(12)]
    for symbol, ratio, offset in (("H", 1., 0), ("O", 2., 6)):
        mean, maximum, fluence = (p.spectrum for p in result.products[offset:offset+6:2])
        for i, energy in enumerate(mean.x):
            r = sqrt(energy * (energy + 1876.)) * ratio / 1000
            column = grid.values_gv.index(r)
            rates = []
            for m, state in enumerate(states):
                ion = state.ion(symbol)
                main = ion.main.y[ion.main.x.index(energy)] if energy in ion.main.x else 0.
                value = (main + ion.nek.y[i]) * access[m, column]
                if symbol == "O":
                    value += ion.akl.y[i] * access[m, grid.values_gv.index(8*r)]
                rates.append(value)
            assert mean.y[i] == pytest.approx(fsum(rates)/12, rel=2e-13, abs=0)
            assert maximum.y[i] == pytest.approx(max(rates), rel=2e-13, abs=0)
            assert fluence.y[i] == pytest.approx(fsum(rates)*2629800, rel=2e-13, abs=0)
    with pytest.raises(ValueError, match="diagnostic mean"):
        apply_gcr_penetration_to_products(products=products, penetration=result.penetration)
    stripped = SpectrumProduct(products[2].kind, products[2].spectrum)
    with pytest.raises(ValueError, match="Missing monthly"):
        apply_ost_geomagnetic_penetration_to_gcr_products(config=cfg, products=(stripped,))
    with pytest.raises(ValueError, match="mission interval"):
        apply_ost_geomagnetic_penetration_to_gcr_products(
            config=replace(cfg, mission=replace(mission, lifetime_years=2)), products=products,
        )
