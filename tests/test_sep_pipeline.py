from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from radar.core.products import SpectrumProduct
from radar.core.log import LogLevel
from radar.core.profiles import (
    OST_134_1044_2007_DOCUMENT,
    MethodologyProfile,
    SourceModelFamily,
    SourceModelMetadata,
)
from radar.core.project import (
    CalculationConfig,
    MethodologyConfig,
    MissionConfig,
    OrbitConfig,
    ShieldingConfig,
)
from radar.core.result import ComponentStatus
from radar.core.spectra import (
    ModelReference,
    ParticleSpecies,
    Spectrum1D,
    TransformationStep,
)
from radar.core.spectrum_ops import mark_spectrum_incomplete
from radar.core.types import (
    AngularBasis,
    AssessmentMode,
    DoseQuantity,
    Particle,
    RadiationProductKind,
    RadiationSource,
    SolarActivityLevel,
    SpectrumAxisKind,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit
from radar.pipelines.sep import (
    SEP_GEOMAGNETIC_PENETRATION_COMPONENT,
    SEP_GEOMAGNETIC_PENETRATION_MODEL_VERSION,
    SEP_LET_COMPONENT,
    SEP_LET_MODEL,
    SEP_LET_MODEL_VERSION,
    SEP_MODEL_COMPONENT,
    SEP_OUTPUT_TABLES_COMPONENT,
    SEP_PIPELINE_COMPONENT,
    SEP_SHIELDING_COMPONENT,
    SEP_SHIELDING_MODEL,
    SEP_SHIELDING_MODEL_VERSION,
    SepPipelineResult,
    calculate_sep_pipeline,
)
from radar.sep.model import SepModelInput, SepModelResult, StaticSepModel


def _config(
    *,
    profile: MethodologyProfile = MethodologyProfile.CUSTOM,
    lifetime_years: int = 2,
    thicknesses_g_cm2: tuple[float, ...] = (0.1,),
) -> CalculationConfig:
    mission = MissionConfig(
        launch_year=2027,
        lifetime_years=lifetime_years,
        solar_activity_level=SolarActivityLevel.MEAN,
    )
    orbit = OrbitConfig.circular(altitude_km=2_000.0, inclination_deg=0.0)

    return CalculationConfig(
        mission=mission,
        orbit=orbit,
        shielding=ShieldingConfig(thicknesses_g_cm2=thicknesses_g_cm2),
        methodology=MethodologyConfig(profile=profile),
    )


def _sep_proton_spectrum(
    *,
    quantity: SpectrumQuantity = SpectrumQuantity.DIFFERENTIAL_FLUENCE,
    y_unit: Unit = Unit.DIFFERENTIAL_FLUENCE,
    model: str = "static_sep_spectrum",
) -> Spectrum1D:
    return Spectrum1D(
        x=(10.0, 30.0, 100.0),
        y=(1.0, 2.0, 3.0),
        x_unit=Unit.MEV,
        y_unit=y_unit,
        quantity=quantity,
        particle=Particle.PROTON,
        source=RadiationSource.SEP,
        model=model,
        species=ParticleSpecies(symbol="p", atomic_number=1, mass_number=1),
    )


def _sep_hze_spectrum(
    *,
    quantity: SpectrumQuantity,
    y_unit: Unit,
    model: str,
) -> Spectrum1D:
    return Spectrum1D(
        x=(10.0, 30.0, 100.0),
        y=(4.0, 5.0, 6.0),
        x_unit=Unit.MEV,
        y_unit=y_unit,
        quantity=quantity,
        particle=Particle.HZE,
        source=RadiationSource.SEP,
        model=model,
        species=ParticleSpecies(symbol="Fe", atomic_number=26, mass_number=56),
    )


def _static_sep_model() -> StaticSepModel:
    return StaticSepModel(
        annual_fluence_spectrum=_sep_proton_spectrum(),
        model="static_sep_test",
        document="test_document",
    )


def _product(
    *,
    kind: RadiationProductKind,
    spectrum: Spectrum1D,
    label: str,
) -> SpectrumProduct:
    return SpectrumProduct(
        kind=kind,
        spectrum=spectrum,
        label=label,
    )


def _normative_products() -> tuple[SpectrumProduct, ...]:
    proton_mission = _sep_proton_spectrum(
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        y_unit=Unit.DIFFERENTIAL_FLUENCE,
        model="ost_sep_test:proton:mission_fluence",
    )
    proton_peak = _sep_proton_spectrum(
        quantity=SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
        y_unit=Unit.DIFFERENTIAL_FLUX,
        model="ost_sep_test:proton:peak_flux",
    )
    proton_mean = _sep_proton_spectrum(
        quantity=SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
        y_unit=Unit.DIFFERENTIAL_FLUX,
        model="ost_sep_test:proton:mean_flux",
    )
    hze_mission = _sep_hze_spectrum(
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        y_unit=Unit.DIFFERENTIAL_FLUENCE,
        model="ost_sep_test:hze:z26_fe:mission_fluence",
    )
    hze_peak = _sep_hze_spectrum(
        quantity=SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
        y_unit=Unit.DIFFERENTIAL_FLUX,
        model="ost_sep_test:hze:z26_fe:peak_flux",
    )
    hze_mean = _sep_hze_spectrum(
        quantity=SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
        y_unit=Unit.DIFFERENTIAL_FLUX,
        model="ost_sep_test:hze:z26_fe:mean_flux",
    )

    return (
        _product(
            kind=RadiationProductKind.MISSION_FLUENCE,
            spectrum=proton_mission,
            label="SEP proton mission fluence",
        ),
        _product(
            kind=RadiationProductKind.PEAK_FLUX,
            spectrum=proton_peak,
            label="SEP proton peak flux",
        ),
        _product(
            kind=RadiationProductKind.MEAN_FLUX,
            spectrum=proton_mean,
            label="SEP proton mean flux",
        ),
        _product(
            kind=RadiationProductKind.MISSION_FLUENCE,
            spectrum=hze_mission,
            label="SEP Fe mission fluence",
        ),
        _product(
            kind=RadiationProductKind.PEAK_FLUX,
            spectrum=hze_peak,
            label="SEP Fe peak flux",
        ),
        _product(
            kind=RadiationProductKind.MEAN_FLUX,
            spectrum=hze_mean,
            label="SEP Fe mean flux",
        ),
    )


@dataclass(frozen=True)
class _NormativeSepModel:
    model_family: SourceModelFamily = SourceModelFamily.OST_134_1044_2007

    @property
    def metadata(self) -> SourceModelMetadata:
        return SourceModelMetadata(
            source=RadiationSource.SEP,
            model_family=self.model_family,
            name="ost_sep_test",
            document=OST_134_1044_2007_DOCUMENT,
        )

    def calculate(self, model_input: SepModelInput) -> SepModelResult:
        products = _normative_products()
        mission_product = products[0]
        return SepModelResult(
            spectrum=mission_product.spectrum,
            lifetime_years=model_input.lifetime_years,
            exceedance_probability=model_input.exceedance_probability,
            model="ost_sep_test",
            document=OST_134_1044_2007_DOCUMENT,
            products=products,
        )


@dataclass(frozen=True)
class _IncompleteNormativeSepModel(_NormativeSepModel):
    reason: str = "SEP source energy domain incomplete: regression"

    def calculate(self, model_input: SepModelInput) -> SepModelResult:
        result = super().calculate(model_input)
        products = tuple(
            replace(
                product,
                spectrum=mark_spectrum_incomplete(product.spectrum, self.reason),
            )
            for product in result.products
        )
        return replace(
            result,
            spectrum=products[0].spectrum,
            products=products,
        )


def _typed_mode_sep_product(
    *,
    kind: RadiationProductKind,
    incomplete: bool,
    mission_duration_s: float,
) -> SpectrumProduct:
    cumulative = kind is RadiationProductKind.MISSION_FLUENCE
    spectrum = Spectrum1D(
        x=(10.0, 30.0, 100.0),
        y=(3.0, 2.0, 1.0),
        x_unit=Unit.MEV,
        y_unit=(
            Unit.DIFFERENTIAL_FLUENCE
            if cumulative
            else Unit.DIFFERENTIAL_FLUX
        ),
        quantity=(
            SpectrumQuantity.DIFFERENTIAL_FLUENCE
            if cumulative
            else SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX
        ),
        particle=Particle.PROTON,
        source=RadiationSource.SEP,
        model="mode_selective_sep",
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY,
        angular_basis=AngularBasis.OMNIDIRECTIONAL_4PI,
        temporal_basis=(
            TemporalBasis.MISSION_TOTAL if cumulative else TemporalBasis.SEP_PEAK
        ),
        location=SpectrumLocation.OUTSIDE_MAGNETOSPHERE,
        species=ParticleSpecies(symbol="p", atomic_number=1, mass_number=1),
        assessment_mode=(
            AssessmentMode.CUMULATIVE if cumulative else AssessmentMode.PEAK
        ),
        mission_duration_s=mission_duration_s if cumulative else None,
        model_reference=ModelReference(
            name="mode_selective_sep",
            version="test-v1",
            document_refs=("test normative document",),
            dataset_refs=("test/mode_selective_sep.csv@sha256:test",),
        ),
        transformation_chain=(
            TransformationStep(name="source_model", version="test-v1"),
        ),
        completeness=SpectrumCompleteness.COMPLETE,
    )
    if incomplete:
        spectrum = mark_spectrum_incomplete(
            spectrum,
            f"{kind.value}_test_incomplete",
        )
    return SpectrumProduct(kind=kind, spectrum=spectrum, label=kind.value)


@dataclass(frozen=True)
class _ModeSelectiveSepModel:
    incomplete_kind: RadiationProductKind

    @property
    def metadata(self) -> SourceModelMetadata:
        return SourceModelMetadata(
            source=RadiationSource.SEP,
            model_family=SourceModelFamily.CUSTOM,
            name="mode_selective_sep",
            document="test normative document",
            version="test-v1",
        )

    def calculate(self, model_input: SepModelInput) -> SepModelResult:
        mission_duration_s = model_input.lifetime_years * 365.25 * 86400.0
        products = tuple(
            _typed_mode_sep_product(
                kind=kind,
                incomplete=kind is self.incomplete_kind,
                mission_duration_s=mission_duration_s,
            )
            for kind in (
                RadiationProductKind.MISSION_FLUENCE,
                RadiationProductKind.PEAK_FLUX,
            )
        )
        return SepModelResult(
            spectrum=products[0].spectrum,
            lifetime_years=model_input.lifetime_years,
            exceedance_probability=model_input.exceedance_probability,
            model="mode_selective_sep",
            document="test normative document",
            products=products,
        )


def test_sep_pipeline_returns_model_products_for_custom_profile() -> None:
    pipeline_result = calculate_sep_pipeline(
        config=_config(lifetime_years=2),
        sep_model=_static_sep_model(),
    )

    assert len(pipeline_result.spectra) == 1
    assert len(pipeline_result.products) == 1
    assert len(pipeline_result.on_orbit_products) == 1
    assert pipeline_result.shielded_products == ()
    assert pipeline_result.let_products == ()
    assert pipeline_result.sep_model_result.lifetime_years == 2
    assert pipeline_result.sep_model_result.model == "static_sep_test"
    assert pipeline_result.sep_model_result.document == "test_document"


def test_sep_pipeline_records_custom_component_statuses_and_tables() -> None:
    pipeline_result = calculate_sep_pipeline(
        config=_config(),
        sep_model=_static_sep_model(),
    )

    result = pipeline_result.calculation_result
    assert result.component_status(SEP_PIPELINE_COMPONENT) is ComponentStatus.COMPLETED
    assert result.component_status(SEP_MODEL_COMPONENT) is ComponentStatus.COMPLETED
    assert result.component_status(SEP_OUTPUT_TABLES_COMPONENT) is ComponentStatus.COMPLETED
    assert result.has_errors() is False

    assert len(result.output_tables) == 1
    assert result.output_tables[0].table_id == "sep_proton_mission_fluence_on_orbit"


def test_sep_pipeline_rejects_model_family_mismatched_profile() -> None:
    with pytest.raises(ValueError, match="model family"):
        calculate_sep_pipeline(
            config=_config(profile=MethodologyProfile.OST_134_1044_2007),
            sep_model=_static_sep_model(),
        )


def test_sep_pipeline_accepts_ost_sep_model_and_integrates_shielding_let() -> None:
    pipeline_result = calculate_sep_pipeline(
        config=_config(
            profile=MethodologyProfile.OST_134_1044_2007,
            thicknesses_g_cm2=(0.1,),
        ),
        sep_model=_NormativeSepModel(),
    )

    assert pipeline_result.calculation_result.has_errors() is False

    assert len(pipeline_result.source_products) == 6
    assert len(pipeline_result.on_orbit_products) == 6
    assert len(pipeline_result.shielded_products) == 2
    assert len(pipeline_result.let_products) == 1
    assert len(pipeline_result.products) == 9
    assert len(pipeline_result.spectra) == 9
    assert pipeline_result.products == (
        *pipeline_result.on_orbit_products,
        *pipeline_result.shielded_products,
        *pipeline_result.let_products,
    )

    assert tuple(product.kind for product in pipeline_result.let_products) == (
        RadiationProductKind.MISSION_LET_FLUENCE,
    )
    assert {
        product.kind for product in pipeline_result.shielded_products
    } == {RadiationProductKind.MISSION_FLUENCE}

    result = pipeline_result.calculation_result
    assert (
        result.component_status(SEP_GEOMAGNETIC_PENETRATION_COMPONENT)
        is ComponentStatus.INCOMPLETE
    )
    assert result.component_status(SEP_SHIELDING_COMPONENT) is ComponentStatus.INCOMPLETE
    assert result.component_status(SEP_LET_COMPONENT) is ComponentStatus.INCOMPLETE
    assert result.component_status(SEP_PIPELINE_COMPONENT) is ComponentStatus.INCOMPLETE
    assert result.component_status(SEP_OUTPUT_TABLES_COMPONENT) is ComponentStatus.COMPLETED

    for source_product, on_orbit_product in zip(
        pipeline_result.source_products,
        pipeline_result.on_orbit_products,
        strict=True,
    ):
        assert on_orbit_product.kind is source_product.kind
        assert on_orbit_product.spectrum.model.startswith(
            f"{source_product.spectrum.model}+"
        )
        assert on_orbit_product.spectrum.x == source_product.spectrum.x
        assert all(
            on_orbit_value <= source_value
            for source_value, on_orbit_value in zip(
                source_product.spectrum.y,
                on_orbit_product.spectrum.y,
                strict=True,
            )
        )

    output_table_ids = {
        table.table_id
        for table in result.output_tables
    }
    assert len(output_table_ids) == 8
    assert "sep_proton_mission_fluence_on_orbit" in output_table_ids
    assert "sep_hze_z26_peak_flux_on_orbit" not in output_table_ids
    assert "sep_t0_1_peak_flux_sep_combined_let_behind_al" not in output_table_ids
    assert (
        "sep_t0_1_mission_fluence_sep_hze_aggregate_let_behind_al"
        in output_table_ids
    )
    assert (
        "sep_t0_1_mission_fluence_sep_proton_total_energy_behind_al"
        in output_table_ids
    )

    model_info_by_name = {
        info.name: info
        for info in result.model_info
    }
    penetration_info = model_info_by_name["ost_134_1044_2007_geomagnetic_penetration"]
    assert penetration_info.version == SEP_GEOMAGNETIC_PENETRATION_MODEL_VERSION
    assert penetration_info.status == "diagnostic"
    qualification_entries = [
        entry for entry in result.log.entries
        if entry.stage == SEP_GEOMAGNETIC_PENETRATION_COMPONENT
        and entry.level is LogLevel.WARNING
    ]
    assert len(qualification_entries) == 1
    assert "shadow qualification unresolved" in dict(qualification_entries[0].details)[
        "qualification_reasons"
    ]
    assert all(
        any("shadow qualification unresolved" in reason
            for reason in product.spectrum.incomplete_reasons)
        for product in pipeline_result.on_orbit_products
    )
    with pytest.raises(ValueError, match="shadow qualification unresolved"):
        pipeline_result.production_release_products()
    assert model_info_by_name[SEP_SHIELDING_MODEL].version == SEP_SHIELDING_MODEL_VERSION
    assert model_info_by_name[SEP_LET_MODEL].version == SEP_LET_MODEL_VERSION


@pytest.mark.parametrize("mode", list(AssessmentMode))
def test_sep_pipeline_geometric_qualification_blocks_each_selected_mode(
    mode: AssessmentMode,
) -> None:
    config = replace(
        _config(profile=MethodologyProfile.OST_134_1044_2007), assessment_mode=mode,
        dose_quantity=(DoseQuantity.DOSE_RATE if mode is AssessmentMode.PEAK
                       else DoseQuantity.ACCUMULATED_DOSE),
        dose_unit=Unit.RAD_PER_SECOND if mode is AssessmentMode.PEAK else Unit.RAD,
    )
    result = calculate_sep_pipeline(config=config, sep_model=_NormativeSepModel())
    assert all(
        not product.spectrum.incomplete_reasons for product in result.source_products
    )
    assert all(
        any("shadow qualification unresolved" in reason
            for reason in product.spectrum.incomplete_reasons)
        for product in result.on_orbit_products
    )
    assert all(
        any("source-orbit correlation" in reason
            for reason in product.spectrum.incomplete_reasons)
        for product in result.on_orbit_products
    )
    assert result.on_orbit_products
    for product in result.on_orbit_products:
        spectrum = product.spectrum
        assert not any("representative of the mission" in r for r in spectrum.incomplete_reasons)
        step = next(s for s in spectrum.transformation_chain if s.name == "geomagnetic_penetration")
        params = dict(step.parameters)
        assert step.version == "appendix_zh_mission_access_v4"
        assert params["operator_orbit_window_scope"] == "full_mission_fixed_source"
        assert float(params["operator_orbit_window_s"]) == config.mission.lifetime_years * 31557600
        assert params["time_multiplier"] == "none"
    with pytest.raises(ValueError, match="shadow qualification unresolved"):
        result.production_release_products()
    with pytest.raises(ValueError, match="source-orbit correlation"):
        result.production_release_products()
    assert all(any("local-time convention" in reason
                   for reason in product.spectrum.incomplete_reasons)
               for product in result.on_orbit_products)
    with pytest.raises(ValueError, match="local-time convention"):
        result.production_release_products()


def test_sep_pipeline_propagates_source_quarantine_to_every_downstream_status() -> None:
    pipeline_result = calculate_sep_pipeline(
        config=_config(
            profile=MethodologyProfile.OST_134_1044_2007,
            thicknesses_g_cm2=(0.1,),
        ),
        sep_model=_IncompleteNormativeSepModel(),
    )
    result = pipeline_result.calculation_result

    for component in (
        SEP_MODEL_COMPONENT,
        SEP_GEOMAGNETIC_PENETRATION_COMPONENT,
        SEP_SHIELDING_COMPONENT,
        SEP_LET_COMPONENT,
        SEP_PIPELINE_COMPONENT,
    ):
        assert result.component_status(component) is ComponentStatus.INCOMPLETE
    with pytest.raises(ValueError, match="SEP source energy domain incomplete"):
        pipeline_result.production_release_products()


def test_sep_unselected_incomplete_mode_does_not_block_cumulative_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "radar.data.integrity.require_release_eligible_normative_resource",
        lambda _path: SimpleNamespace(sha256="test"),
    )
    pipeline_result = calculate_sep_pipeline(
        config=_config(),
        sep_model=_ModeSelectiveSepModel(
            incomplete_kind=RadiationProductKind.PEAK_FLUX,
        ),
    )

    result = pipeline_result.calculation_result
    assert result.component_status(SEP_MODEL_COMPONENT) is ComponentStatus.COMPLETED
    assert result.component_status(SEP_PIPELINE_COMPONENT) is ComponentStatus.COMPLETED
    released = pipeline_result.production_release_products()
    assert tuple(product.kind for product in released) == (
        RadiationProductKind.MISSION_FLUENCE,
    )


def test_sep_selected_incomplete_mode_blocks_cumulative_release() -> None:
    pipeline_result = calculate_sep_pipeline(
        config=_config(),
        sep_model=_ModeSelectiveSepModel(
            incomplete_kind=RadiationProductKind.MISSION_FLUENCE,
        ),
    )

    result = pipeline_result.calculation_result
    assert result.component_status(SEP_MODEL_COMPONENT) is ComponentStatus.INCOMPLETE
    assert result.component_status(SEP_PIPELINE_COMPONENT) is ComponentStatus.INCOMPLETE
    with pytest.raises(ValueError, match="mission_fluence_test_incomplete"):
        pipeline_result.production_release_products()


def test_sep_pipeline_result_rejects_empty_spectra() -> None:
    valid_result = calculate_sep_pipeline(
        config=_config(),
        sep_model=_static_sep_model(),
    )

    with pytest.raises(ValueError, match="at least one spectrum"):
        SepPipelineResult(
            calculation_result=valid_result.calculation_result,
            sep_model_result=valid_result.sep_model_result,
            spectra=(),
        )


def test_sep_pipeline_result_rejects_mismatched_products() -> None:
    valid_result = calculate_sep_pipeline(
        config=_config(),
        sep_model=_static_sep_model(),
    )

    with pytest.raises(ValueError, match="product spectra"):
        SepPipelineResult(
            calculation_result=valid_result.calculation_result,
            sep_model_result=valid_result.sep_model_result,
            spectra=valid_result.spectra,
            products=(
                SpectrumProduct(
                    kind=RadiationProductKind.MISSION_FLUENCE,
                    spectrum=_sep_proton_spectrum(model="other"),
                ),
            ),
        )


def test_sep_pipeline_result_rejects_spectra_not_from_model_result() -> None:
    valid_result = calculate_sep_pipeline(
        config=_config(),
        sep_model=_static_sep_model(),
    )

    spectrum = valid_result.spectra[0]
    other_spectrum = Spectrum1D(
        x=spectrum.x,
        y=(20.0, 40.0, 60.0),
        x_unit=spectrum.x_unit,
        y_unit=spectrum.y_unit,
        quantity=spectrum.quantity,
        particle=spectrum.particle,
        source=spectrum.source,
        model=spectrum.model,
    )

    with pytest.raises(ValueError, match="model result spectra"):
        SepPipelineResult(
            calculation_result=valid_result.calculation_result,
            sep_model_result=valid_result.sep_model_result,
            spectra=(other_spectrum,),
        )
