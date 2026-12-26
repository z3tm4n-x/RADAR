"""Offline Wolf series, profile separation and coverage before magnetic access."""

from dataclasses import replace
from math import inf, nan, nextafter
from typing import Literal

import pytest

from radar.core.products import select_products_for_assessment_mode
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.types import AssessmentMode, Particle, SpectrumCompleteness
from radar.gcr.model import GcrModelInput, gost_gcr_solar_state_for_timeline_month
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.sep.event_count import SepEventCountPolicy
from radar.sep.model import OST_SEP_Q_REASON, SepModelInput
from radar.solar_activity.gost import GOST_WOLF_FALLBACK, GOST_WOLF_UNVERIFIED, GostWolfSeries
from radar.solar_activity.model import absolute_month_index, build_calculation_solar_activity


def _config(
    profile: MethodologyProfile = MethodologyProfile.OST_WITH_GOST_SEP_GCR,
    q: float = 0.1, start: int = 2026,
) -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(launch_year=start, lifetime_years=1, sep_exceedance_probability=q),
        orbit=OrbitConfig.circular(altitude_km=400.0, inclination_deg=51.6),
        methodology=MethodologyConfig(profile=profile),
    )


def _series(version: Literal["1.0", "2.0"] = "1.0") -> GostWolfSeries:
    # Synthetic test only: Sep 2024 ... Mar 2026 observed, forecast from March.
    return GostWolfSeries(
        version=version, source="synthetic monthly", first_month=(2024, 9),
        observed=tuple(float(i) for i in range(10, 29)),
        forecast_first_month=(2026, 3), quarterly_forecast=(30., 60., 90., 120.),
        forecast_source="synthetic quarterly",
    )


def test_observations_win_overlap_and_forecast_is_bounded() -> None:
    values = _series()
    assert values.mission_values(2026, 1) == (26, 27, 28, 40, 50, 60, 70, 80, 90, 100, 110, 120)
    with pytest.raises(ValueError, match="2027-01"):
        values.mission_values(2026, 2)
    with pytest.raises(ValueError, match="2024-08"):
        values.monthly_value(absolute_month_index(2024, 8))
    with pytest.raises(ValueError, match="Gap"):
        replace(values, forecast_first_month=(2026, 5))
    with pytest.raises(ValueError, match="source"):
        replace(values, forecast_source="")
    for bad in (nan, inf, -0.5):
        with pytest.raises(ValueError, match="finite"):
            replace(values, observed=(bad,))
    assert replace(values, source="another revision").dataset_ref != values.dataset_ref
    assert _series("2.0").dataset_ref != values.dataset_ref


@pytest.mark.parametrize(("version", "coefficient"), (("1.0", 0.013), ("2.0", 0.00925)))
def test_dated_series_is_used_without_rescaling_or_replacing_ost_components(
    version: Literal["1.0", "2.0"], coefficient: float,
) -> None:
    config = _config()
    series = _series(version)
    sep, gcr, _ = source_model_instances_for_pipeline_config(config, gost_wolf_series=series)
    _, default, _ = source_model_instances_for_pipeline_config(config)
    result = sep.calculate(SepModelInput(config.mission))
    meta = {k: v for step in result.spectrum.transformation_chain for k, v in step.parameters}
    assert meta["gost_wolf_version"] == version
    assert float(meta["expected_events"]) == pytest.approx(coefficient * 801)
    assert meta["gost_wolf_dataset"] == series.dataset_ref
    assert all(GOST_WOLF_UNVERIFIED in p.spectrum.incomplete_reasons for p in result.products)
    assert gcr.solar_activity == default.solar_activity
    state = gost_gcr_solar_state_for_timeline_month(
        solar_activity=gcr.solar_activity, mission_month_index=0, gost_wolf_series=series,
    )
    assert (state.wolf_number, state.wolf_version) == (10.5, version)
    ion = gcr.calculate_source_spectra().ion("He")
    proxy = default.calculate_source_spectra().ion("He")
    assert ion.main.y != proxy.main.y
    assert ion.nek == proxy.nek and ion.akl == proxy.akl
    assert ion.main.model_reference.dataset_refs == (series.dataset_ref,)
    assert series.dataset_ref in ion.total.model_reference.dataset_refs
    gcr = replace(gcr, symbols=("H",))
    mission = gcr.calculate(GcrModelInput(config.mission))
    assert dict(mission.method_metadata)["gost_wolf_version"] == version
    assert all(GOST_WOLF_UNVERIFIED in p.spectrum.incomplete_reasons for p in mission.products)
    with pytest.raises(ValueError, match="version"):
        replace(sep, gost_wolf_series=_series("1.0" if version == "2.0" else "2.0")).calculate(
            SepModelInput(config.mission),
        )


def test_missing_history_must_not_wrap_or_borrow_ost_g1() -> None:
    short = replace(_series(), first_month=(2024, 10), observed=_series().observed[1:])
    with pytest.raises(ValueError, match="2024-09"):
        source_model_instances_for_pipeline_config(_config(), gost_wolf_series=short)
    # The same history is not required for SEP; its OST GCR neighbour is unchanged.
    cfg = _config(MethodologyProfile.OST_WITH_GOST_SEP)
    sep, gcr, _ = source_model_instances_for_pipeline_config(cfg, gost_wolf_series=short)
    assert sep.monthly_smoothed_wolf_numbers == short.mission_values(2026, 1)
    assert gcr == source_model_instances_for_pipeline_config(cfg)[1]
    with pytest.raises(ValueError, match="without a configured GOST"):
        source_model_instances_for_pipeline_config(
            _config(MethodologyProfile.OST_134_1044_2007), gost_wolf_series=short,
        )


def test_even_cycle_has_shorter_lag_and_missing_history_is_an_error() -> None:
    solar = build_calculation_solar_activity(_config(start=2031))
    data = GostWolfSeries("1.0", "test", (2030, 7), (10., 20., 30., 40., 50., 60., 70.))
    state = gost_gcr_solar_state_for_timeline_month(
        solar_activity=solar, mission_month_index=0, gost_wolf_series=data,
    )
    assert state.wolf_number == 15
    with pytest.raises(ValueError, match="2030-07"):
        gost_gcr_solar_state_for_timeline_month(
            solar_activity=solar, mission_month_index=0,
            gost_wolf_series=replace(data, first_month=(2030, 8)),
        )


@pytest.mark.parametrize("mode", (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE))
def test_engineering_readings_do_not_authorize_normative_export(mode: AssessmentMode) -> None:
    cfg = _config(MethodologyProfile.OST_134_1044_2007)
    sep, gcr, _ = source_model_instances_for_pipeline_config(cfg)
    solar = sep.calculate(SepModelInput(cfg.mission))
    # Keep the full OST ion roster so an unrelated missing-ion warning
    # cannot mask the independent V.1 release check on the H spectrum.
    galactic = replace(gcr, solar_activity=None).calculate(GcrModelInput(cfg.mission))
    for products, particle, expected in (
        (solar.products, Particle.HZE, "B.6"), (galactic.products, Particle.PROTON, "V.1"),
    ):
        selected = select_products_for_assessment_mode(products, mode)
        product = next(p for p in selected if p.spectrum.particle is particle)
        assert product.spectrum.completeness is SpectrumCompleteness.COMPLETE
        product.validate_calculation_contract()
        with pytest.raises(ValueError, match=expected):
            select_products_for_assessment_mode((product,), mode, validate_for_release=True)


@pytest.mark.parametrize("q", [0.001, nextafter(0.01, 0), 0.01, 0.5, nextafter(0.5, 1), 0.9])
def test_ost_probability_limit_applies_to_ost_particles_only(q: float) -> None:
    for profile in (MethodologyProfile.OST_134_1044_2007, MethodologyProfile.OST_WITH_GOST_SEP_GCR):
        cfg = _config(profile, q)
        sep, gcr, _ = source_model_instances_for_pipeline_config(cfg)
        gost = profile is MethodologyProfile.OST_WITH_GOST_SEP_GCR
        products = sep.calculate(SepModelInput(cfg.mission)).products
        assert {p.spectrum.particle for p in products} == {Particle.PROTON, Particle.HZE}
        for product in products:
            s = product.spectrum
            outside = not 0.01 <= q <= 0.5 and (not gost or s.particle is Particle.HZE)
            assert (OST_SEP_Q_REASON in s.incomplete_reasons) == outside
            assert (GOST_WOLF_FALLBACK in s.incomplete_reasons) == gost
            if outside or gost:
                assert s.completeness is SpectrumCompleteness.INCOMPLETE
        if gost:
            assert GOST_WOLF_FALLBACK in gcr.calculate_source_spectra().ion("H").total.incomplete_reasons
            with pytest.raises(ValueError, match="G.1"):
                replace(sep, event_count_policy=SepEventCountPolicy.GOST_R_25645_165_2025_W2_0).calculate(
                    SepModelInput(cfg.mission),
                )
