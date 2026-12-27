"""Stage 4.2: isolate the source time operators, before orbit or shielding.

The GOST profiles use both diagnostic G.1 and synthetic dated series
on each Wolf scale. Rebuild the calendar separately from the model;
the scalar source formulae are checked in the component controls.
"""

from dataclasses import replace
from math import floor, fsum, pi, sqrt

import pytest

from radar.core.products import select_products_for_assessment_mode
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.types import AssessmentMode, SpectrumLocation, TemporalBasis
from radar.core.units import Unit
from radar.gcr.components import (
    GostGcrSolarState,
    GostWolfVersion,
    OstGcrSolarState,
    gost_main_gcr_differential_flux_directional_m2_s_sr_gev,
    ost_akl_differential_flux_omnidirectional_cm2_s_mev_per_nucleon,
    ost_main_gcr_differential_flux_directional_m2_s_sr_gev,
    ost_nek_differential_flux_omnidirectional_cm2_s_mev_per_nucleon,
)
from radar.gcr.model import (
    GcrModelInput,
    GostGcrModel,
    OstGcrModel,
    ost_gcr_delay_months_for_timeline_energy,
)
from radar.gcr.parameters import (
    get_gost_gcr_ion_parameters,
    get_ost_akl_parameters,
    get_ost_gcr_ion_parameters,
    get_ost_nek_parameter,
)
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.sep.model import GostSepModel, OstSepModel, SepModelInput
from radar.sep.proton_spectrum import (
    SepProtonSpectrumProduct,
    evaluate_sep_proton_spectrum,
    lookup_sep_proton_coefficients_interpolated,
)
from radar.solar_activity.gost import GostWolfSeries
from radar.solar_activity.model import build_mission_solar_activity
from radar.solar_activity.ost import ost_wolf_number_cycle_table

_GRID = (10.0, 100.0, 1000.0)
_YEAR = 365.25 * 86400
_MEAN_G1 = (7.1, 19.4, 63.2, 98.4, 107.4, 104.9, 82.0, 55.1, 34.5, 21.3, 11.7)


def _wolf(month: float) -> float:
    """Months since January 2020, including the history before launch."""
    return _MEAN_G1[floor(month / 12) % 11]


def _monthly_flux(
    month: int, energy: float, symbol: str, gost: bool, scale: GostWolfVersion | None,
) -> float:
    cycle_offset, phase = divmod(month, 132)
    cycle = 25 + cycle_offset
    midpoint = month + 0.5
    current = _wolf(midpoint)
    if gost:
        ion = get_gost_gcr_ion_parameters()[symbol]
        lag = 15.5 if cycle % 2 else 5.5
        main = gost_main_gcr_differential_flux_directional_m2_s_sr_gev(
            kinetic_energy_gev_per_nucleon=energy / 1000,
            parameters=ion,
            solar_state=GostGcrSolarState(
                month - lag - 46.0 if scale else _wolf(midpoint - lag), scale or "1.0",
            ),
        )
    else:
        ion = get_ost_gcr_ion_parameters()[symbol]
        # V.8–V.9: only the Wolf number in tau is read 16 months earlier.
        rigidity = sqrt(energy * (energy + 2 * 938.0)) * ion.mass_number / ion.z / 1000
        tau = ((_wolf(midpoint - 16) - 7.1) / 107.4) ** 0.2
        if cycle % 2:
            tau = -tau
        lag = (16.5 * rigidity**-0.1 * (1 + tau) + 7.5 * rigidity**-0.45 * (1 - tau)) / 2
        main = ost_main_gcr_differential_flux_directional_m2_s_sr_gev(
            kinetic_energy_gev_per_nucleon=energy / 1000,
            parameters=ion,
            solar_state=OstGcrSolarState(
                current, _wolf(midpoint - lag), 7.1, 107.4, cycle, phase >= 48,
            ),
        )
    nek = get_ost_nek_parameter(ion.z)
    assert nek is not None
    nek_flux = ost_nek_differential_flux_omnidirectional_cm2_s_mev_per_nucleon(
        kinetic_energy_mev_per_nucleon=energy, parameters=nek, wolf_number=current,
    )
    akl = 0.0
    if symbol == "He":
        # Distance in months from the midpoint to the nearest cycle boundary.
        akl = ost_akl_differential_flux_omnidirectional_cm2_s_mev_per_nucleon(
            kinetic_energy_mev_per_nucleon=energy, parameters=get_ost_akl_parameters()["He"],
            years_from_cycle_start=min(phase + 0.5, 131.5 - phase) / 12,
        )
    return 4 * pi * main * 1e-7 + nek_flux + akl


def test_ost_delay_uses_model_rigidity_before_calendar_lookup() -> None:
    """A small change in the lag can disappear in the annual G.1 lookup."""
    mission = MissionConfig(launch_year=2026, lifetime_years=1)
    solar = build_mission_solar_activity(
        mission=mission, cycle_table=ost_wolf_number_cycle_table(mission.solar_activity_level),
        reference_start_year=2020, reference_cycle_number=25,
    )
    # January 2026 minus 16 months: September 2024, W = 107.4, cycle 25.
    tau = -((107.4 - 7.1) / 107.4) ** 0.2
    r = 2 * sqrt(10 * (10 + 2 * 938.0)) / 1000
    expected = (16.5 * r**-0.1 * (1 + tau) + 7.5 * r**-0.45 * (1 - tau)) / 2
    actual = ost_gcr_delay_months_for_timeline_energy(
        solar_activity=solar, mission_month_index=0,
        energy_mev_per_nucleon=10.0, mass_to_charge=2.0,
    )
    assert actual == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize("start,years", [(2026, 1), (2026, 5), (2030, 1), (2030, 5)])
@pytest.mark.parametrize(
    "gost,scale", [(False, None), (True, None), (True, "1.0"), (True, "2.0")],
    ids=["ost", "gost-g1-diagnostic", "gost-w1", "gost-w2"],
)
def test_source_calendar_and_products(
    start: int, years: int, gost: bool, scale: GostWolfVersion | None,
) -> None:
    profile = (MethodologyProfile.OST_WITH_GOST_SEP_GCR if gost
               else MethodologyProfile.OST_134_1044_2007)
    cfg = CalculationConfig(
        mission=MissionConfig(launch_year=start, lifetime_years=years, sep_exceedance_probability=0.1),
        orbit=OrbitConfig.circular(altitude_km=400, inclination_deg=51.6),
        methodology=MethodologyConfig(profile=profile),
    )
    # September 2024 = month 56 relative to Jan 2020; W(m) = m - 46.
    # The same test numbers on each scale are NOT a conversion of the series.
    series = GostWolfSeries(
        scale, "synthetic ramp", (2024, 9), tuple(float(i) for i in range(10, 134)),
    ) if scale else None
    sep, gcr, _ = source_model_instances_for_pipeline_config(
        cfg, sep_energy_grid_mev=_GRID, sep_hze_energy_grid_mev_per_nucleon=None,
        gcr_energy_grid_mev_per_nucleon=_GRID, gost_wolf_series=series,
    )
    gcr = replace(gcr, symbols=("H", "He"))
    first = (start - 2020) * 12
    months = range(first, first + years * 12)
    wolves = tuple(month - 46.0 if scale else _wolf(month) for month in months)
    assert sep.monthly_smoothed_wolf_numbers == wolves
    assert tuple(p.cycle_number for p in gcr.solar_activity.months) == tuple(
        25 + m // 132 for m in months
    )
    events = (0.00925 if scale == "2.0" else 0.0130 if gost else 0.0135) * fsum(wolves)
    solar = sep.calculate(SepModelInput(cfg.mission))
    galactic = gcr.calculate(GcrModelInput(cfg.mission, gcr.solar_activity))
    assert int(dict(galactic.method_metadata)["gcr_time_bin_count"]) == len(months)

    for mode in (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE):
        peak = mode is AssessmentMode.PEAK
        selected = select_products_for_assessment_mode(solar.products + galactic.products, mode)
        assert len(selected) == 3  # No integral or diagnostic mean in the public selection.
        for product in selected:
            assert product.spectrum.assessment_mode is mode
            assert product.spectrum.location is SpectrumLocation.OUTSIDE_MAGNETOSPHERE
        proton = selected[0].spectrum
        assert proton.temporal_basis is (TemporalBasis.SEP_PEAK if peak else TemporalBasis.MISSION_TOTAL)
        assert proton.y_unit is (Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE)
        step = next(s for s in proton.transformation_chain if s.name == "sep_normative_source_spectrum")
        assert float(dict(step.parameters)["expected_events"]) == pytest.approx(events, rel=1e-14)
        kind = SepProtonSpectrumProduct.PEAK_FLUX if peak else SepProtonSpectrumProduct.FLUENCE
        coefficients = lookup_sep_proton_coefficients_interpolated(
            sep._coefficient_records(), model=sep.coefficient_model, product=kind,
            event_count=events, probability=0.1,
        )
        raw = evaluate_sep_proton_spectrum(energy_grid_mev=_GRID, coefficients=coefficients)
        expected = tuple(4 * pi * y for y in raw) if peak else raw
        assert proton.y == pytest.approx(expected, rel=1e-13, abs=0)

        for product in selected[1:]:
            spectrum = product.spectrum
            assert spectrum.species is not None
            symbol = spectrum.species.symbol
            assert spectrum.x == _GRID
            assert spectrum.temporal_basis is (
                TemporalBasis.SOURCE_MAXIMUM if peak else TemporalBasis.MISSION_TOTAL
            )
            if symbol == "H":
                assert spectrum.y_unit is (Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE)
            else:
                assert symbol == "He"
                assert spectrum.y_unit is (
                    Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY if peak
                    else Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY
                )
            for energy, value in zip(_GRID, spectrum.y, strict=True):
                samples = [_monthly_flux(m, energy, symbol, gost, scale) for m in months]
                target = max(samples) if peak else fsum(samples) * (_YEAR / 12)
                assert value == pytest.approx(target, rel=1e-13, abs=0)


@pytest.mark.parametrize("model_class", [OstGcrModel, GostGcrModel])
def test_constant_gcr_flux_scales_only_fluence(model_class: type[OstGcrModel | GostGcrModel]) -> None:
    model = model_class(energy_grid_mev_per_nucleon=_GRID, symbols=("H",))
    constant = model.calculate_source_spectra().ion("H").total.y
    for years in (1, 5):
        mission = MissionConfig(launch_year=2026, lifetime_years=years)
        products = model.calculate(GcrModelInput(mission)).products
        peak, = select_products_for_assessment_mode(products, AssessmentMode.PEAK)
        total, = select_products_for_assessment_mode(products, AssessmentMode.CUMULATIVE)
        assert peak.spectrum.y == constant
        assert total.spectrum.y == pytest.approx(tuple(y * years * _YEAR for y in constant), rel=1e-14, abs=0)


@pytest.mark.parametrize("model_class", [OstSepModel, GostSepModel])
def test_equal_sep_event_statistics_need_no_additional_duration_factor(
    model_class: type[OstSepModel],
) -> None:
    # Equal sum W, not equal mean W. For real missions the SEP peak can change.
    cases = []
    for years, wolf in ((1, 50.0), (5, 10.0)):
        mission = MissionConfig(launch_year=2026, lifetime_years=years, sep_exceedance_probability=0.1)
        model = model_class(energy_grid_mev=_GRID, monthly_smoothed_wolf_numbers=(wolf,) * (12 * years))
        products = model.calculate(SepModelInput(mission)).products
        cases.append(tuple(
            select_products_for_assessment_mode(products, mode)[0].spectrum.y
            for mode in (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE)
        ))
    assert cases[0] == cases[1]
