"""GCR routing of a proton output grid without reducing incident point samples."""

from __future__ import annotations

from dataclasses import replace
from math import inf, isfinite, nextafter
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest

from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig
from radar.core.spectra import Spectrum1D, TransformationStep
from radar.core.types import AssessmentMode, DoseQuantity, RadiationProductKind
from radar.core.units import Unit
from radar.gcr import pipeline_shielding, shielding
from radar.gcr.model import (
    GcrModelInput,
    GcrModelProtocol,
    GcrModelResult,
    GostGcrModel,
    OstGcrModel,
    StaticGcrModel,
)
from radar.pipelines import gcr as pipeline
from radar.shielding.hze_policy import HzeTransportOptions
from test_gcr_pipeline import _config, _typed_mode_gcr_spectrum
from test_gcr_shielding import _proton_product, _tables


BASE_GRID = (10.0, 30.0, 100.0)
OTHER_GRID = (5.0, 20.0, 80.0)
GUARDED_GRID = (10.0, 30.0, nextafter(30.0, inf), 100.0)


class _ReachedShielding(Exception):
    """Stop a routing-only test before physical transport."""


def _guarded_spectrum() -> Spectrum1D:
    return replace(_proton_product().spectrum, x=GUARDED_GRID, y=(2.0, 2.0, 5.0, 5.0))


def _ost_config(mode: AssessmentMode = AssessmentMode.PEAK) -> CalculationConfig:
    return replace(
        _config(),
        methodology=MethodologyConfig(profile=MethodologyProfile.OST_134_1044_2007),
        assessment_mode=mode,
        dose_quantity=(DoseQuantity.DOSE_RATE if mode is AssessmentMode.PEAK
                       else DoseQuantity.ACCUMULATED_DOSE),
        dose_unit=Unit.RAD_PER_SECOND if mode is AssessmentMode.PEAK else Unit.RAD,
    )


def _fail_expensive(*args: object, **kwargs: object) -> NoReturn:
    pytest.fail("Invalid output grid reached an expensive calculation.")


@pytest.mark.parametrize("mode", (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE))
@pytest.mark.parametrize("native_hze", (False, True))
@pytest.mark.parametrize(
    ("model_kind", "explicit", "expected"),
    (
        ("event", None, BASE_GRID),
        ("event", OTHER_GRID, OTHER_GRID),
        ("ost", None, None),
        ("ost", OTHER_GRID, OTHER_GRID),
        ("gost", None, BASE_GRID),
        ("gost", OTHER_GRID, OTHER_GRID),
        ("static", None, None),
        ("static", OTHER_GRID, OTHER_GRID),
    ),
)
def test_pipeline_grid_selection_is_explicit_or_actual_discontinuity_model(
    monkeypatch: pytest.MonkeyPatch,
    model_kind: str,
    explicit: tuple[float, ...] | None,
    expected: tuple[float, ...] | None,
    native_hze: bool,
    mode: AssessmentMode,
) -> None:
    """Metadata does not opt static or ordinary OST models into source-grid routing."""
    kind = (RadiationProductKind.MAXIMUM_FLUX if mode is AssessmentMode.PEAK
            else RadiationProductKind.MISSION_FLUENCE)
    source = replace(
        _typed_mode_gcr_spectrum(kind=kind, incomplete=False),
        x=GUARDED_GRID, y=(2.0, 2.0, 5.0, 5.0),
        transformation_chain=(TransformationStep(
            name="ost_gcr_lag_boundary_grid", version="1",
            parameters=(("policy", "annual_wlag_crossing_bracket_union"),),
        ),),
    )
    static = StaticGcrModel(spectra=(source,), model="ost_gcr_lag_boundary_grid")
    result = static.calculate(GcrModelInput(_config().mission))
    model: GcrModelProtocol
    if model_kind in ("event", "ost"):
        model = OstGcrModel(
            energy_grid_mev_per_nucleon=BASE_GRID, symbols=("H",),
            lag_boundary_grid=model_kind == "event",
        )
    elif model_kind == "gost":
        model = GostGcrModel(energy_grid_mev_per_nucleon=BASE_GRID, symbols=("H",))
    else:
        model = static

    def fixed_result(*args: object, **kwargs: object) -> GcrModelResult:
        return result

    def stop_at_shielding(**kwargs: object) -> NoReturn:
        calls.append(kwargs)
        raise _ReachedShielding

    calls: list[dict[str, object]] = []
    selected_hze = object() if native_hze else None
    monkeypatch.setattr(type(model), "calculate", fixed_result)
    monkeypatch.setattr(pipeline, "_calculate_source_spectra_if_supported", lambda *a: None)
    monkeypatch.setattr(pipeline, "validate_source_model_metadata_for_profile", lambda **kw: None)
    monkeypatch.setattr(pipeline, "build_calculation_solar_activity", lambda config: None)
    monkeypatch.setattr(pipeline, "resolve_hze_transport", lambda **kw: selected_hze)
    monkeypatch.setattr(
        pipeline, "apply_ost_geomagnetic_penetration_to_gcr_products",
        lambda **kw: SimpleNamespace(
            products=kw["products"], penetration=SimpleNamespace(model="test", parameters=()),
            rigidity_grid=SimpleNamespace(values_gv=(1.0, 2.0)),
        ),
    )
    monkeypatch.setattr(pipeline, "load_normative_shielding_tables", lambda **kw: _tables())
    monkeypatch.setattr(pipeline, "calculate_gcr_shielding_let_products", stop_at_shielding)
    with pytest.raises(_ReachedShielding):
        pipeline.calculate_gcr_pipeline(
            _ost_config(mode), model,
            hze_transport=cast(HzeTransportOptions | None, selected_hze),
            proton_output_energy_centers_mev=explicit,
        )
    assert len(calls) == 1
    if expected is None:
        assert "proton_output_energy_centers_mev" not in calls[0]
    else:
        assert calls[0]["proton_output_energy_centers_mev"] == expected
    products = calls[0]["products"]
    assert isinstance(products, tuple) and len(products) == 1
    assert products[0].spectrum.x == GUARDED_GRID
    assert products[0].spectrum.y == source.y
    assert products[0].spectrum.mission_duration_s == source.mission_duration_s
    assert products[0].kind is kind
    assert calls[0].get("hze_transport") is selected_hze


@pytest.mark.parametrize("bad_grid", (
    (), (1.0,), (2.0, 1.0), (1.0, 1.0), (0.0, 2.0),
    (True, 2.0), (1.0, inf), (1.0, float("nan")),
    (30.0, nextafter(30.0, inf)), [1.0, 2.0],
))
def test_pipeline_rejects_bad_explicit_grid_before_source_or_transport(
    monkeypatch: pytest.MonkeyPatch, bad_grid: object,
) -> None:
    model = OstGcrModel(energy_grid_mev_per_nucleon=BASE_GRID, symbols=("H",),
                        lag_boundary_grid=True)
    monkeypatch.setattr(OstGcrModel, "calculate", _fail_expensive)
    monkeypatch.setattr(pipeline, "resolve_hze_transport", _fail_expensive)
    monkeypatch.setattr(pipeline, "build_calculation_solar_activity", _fail_expensive)
    with pytest.raises(ValueError):
        pipeline.calculate_gcr_pipeline(
            _ost_config(), model,
            proton_output_energy_centers_mev=cast(tuple[float, ...], bad_grid),
        )


def test_pipeline_validates_automatic_base_grid_before_event_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = OstGcrModel(energy_grid_mev_per_nucleon=GUARDED_GRID, symbols=("H",),
                        lag_boundary_grid=True)
    monkeypatch.setattr(OstGcrModel, "calculate", _fail_expensive)
    monkeypatch.setattr(pipeline, "resolve_hze_transport", _fail_expensive)
    with pytest.raises(ValueError):
        pipeline.calculate_gcr_pipeline(_ost_config(), model)


@pytest.mark.parametrize("explicit", (None, OTHER_GRID))
def test_proton_orchestration_forwards_grid_only_when_selected(
    monkeypatch: pytest.MonkeyPatch, explicit: tuple[float, ...] | None,
) -> None:
    source = _proton_product().spectrum
    calls: list[dict[str, object]] = []

    def record(**kwargs: object) -> Spectrum1D:
        calls.append(kwargs)
        return source

    for name in (
        "shield_proton_spectrum_primary_through_al",
        "apply_proton_nonelastic_survival_to_primary_spectrum",
        "calculate_secondary_proton_spectrum_through_al",
    ):
        monkeypatch.setattr(shielding, name, record)
    shielding.calculate_gcr_proton_shielding_spectrum(
        spectrum=source, tables=_tables(), thickness_g_cm2=0.1,
        proton_output_energy_centers_mev=explicit,
    )
    assert len(calls) == 3
    for call in calls:
        assert call.get("spectrum", call.get("incident_spectrum")) is source
        if explicit is None:
            assert "output_energy_centers_mev" not in call
        else:
            assert call["output_energy_centers_mev"] is explicit


@pytest.mark.parametrize("survival", (False, True))
@pytest.mark.parametrize("secondary", (False, True))
def test_actual_guarded_proton_components_align_on_separate_output_grid(
    survival: bool, secondary: bool,
) -> None:
    source = _guarded_spectrum()
    result = shielding.calculate_gcr_proton_shielding_spectrum(
        spectrum=source, tables=_tables(secondary_sigma_barn=0.01), thickness_g_cm2=0.1,
        include_nonelastic_survival=survival, include_secondary_protons=secondary,
        secondary_depth_steps=2, survival_integration_steps=2,
        proton_output_energy_centers_mev=OTHER_GRID,
    )
    assert source.x == GUARDED_GRID
    for spectrum in (result.primary, result.primary_survived, result.secondary, result.total):
        assert spectrum.x == OTHER_GRID
        assert spectrum.bin_edges == result.primary.bin_edges
        assert all(isfinite(value) and value >= 0.0 for value in spectrum.y)
    assert result.primary_survived.y == result.primary.y  # zero MT=3 fixture
    assert result.total.y == tuple(a + b for a, b in zip(
        result.primary_survived.y, result.secondary.y, strict=True,
    ))


def test_zero_shield_explicit_grid_preserves_original_guarded_spectrum_and_metadata() -> None:
    source = _guarded_spectrum()
    tables = _tables()
    baseline = shielding.calculate_gcr_proton_shielding_spectrum(
        spectrum=source, tables=tables, thickness_g_cm2=0.0,
    )
    explicit = shielding.calculate_gcr_proton_shielding_spectrum(
        spectrum=source, tables=tables, thickness_g_cm2=0.0,
        proton_output_energy_centers_mev=OTHER_GRID,
    )
    assert explicit == baseline
    for spectrum in (explicit.primary, explicit.primary_survived, explicit.total):
        assert spectrum.x == source.x and spectrum.y == source.y
    assert explicit.secondary.x == source.x
    assert explicit.secondary.y == (0.0,) * len(source.x)


def test_all_gcr_wrappers_route_grid_and_keep_zero_identity() -> None:
    source_product = replace(_proton_product(), spectrum=_guarded_spectrum())
    tables = _tables()
    direct = shielding.calculate_gcr_proton_shielding_product(
        product=source_product, tables=tables, thickness_g_cm2=0.1,
        proton_output_energy_centers_mev=OTHER_GRID,
    )
    assert direct.spectrum.x == OTHER_GRID
    legacy_bulk = shielding.calculate_gcr_shielding_products(
        products=(source_product,), tables=tables, thickness_g_cm2=0.1,
        proton_output_energy_centers_mev=OTHER_GRID,
    )
    assert legacy_bulk[0] == direct
    results = pipeline_shielding.calculate_gcr_shielding_let_products(
        products=(source_product,), tables=tables, thicknesses_g_cm2=(0.0, 0.1),
        proton_output_energy_centers_mev=OTHER_GRID,
    )
    assert results[0].shielded_products[0].spectrum.x == GUARDED_GRID
    assert results[1].shielded_products[0].spectrum.x == OTHER_GRID


def test_gcr_wrappers_reject_bad_grid_before_hze_and_zero_shield_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from radar.shielding import hze_policy

    source = _proton_product()
    tables = _tables()
    monkeypatch.setattr(hze_policy, "resolve_hze_transport", _fail_expensive)
    monkeypatch.setattr(shielding, "shield_proton_spectrum_primary_through_al", _fail_expensive)
    with pytest.raises(ValueError):
        shielding.calculate_gcr_proton_shielding_spectrum(
            spectrum=source.spectrum, tables=tables, thickness_g_cm2=0.0,
            proton_output_energy_centers_mev=(1.0, 1.0),
        )
    with pytest.raises(ValueError):
        pipeline_shielding.calculate_gcr_shielding_let_products_for_thickness(
            products=(source,), tables=tables, thickness_g_cm2=0.0,
            proton_output_energy_centers_mev=(1.0, 1.0),
        )
    with pytest.raises(ValueError):
        pipeline_shielding.calculate_gcr_shielding_let_products(
            products=(source,), tables=tables, thicknesses_g_cm2=(0.0,),
            proton_output_energy_centers_mev=(1.0, 1.0),
        )
