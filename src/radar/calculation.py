"""Calculation execution entry points."""

from __future__ import annotations

import json

from radar.aggregate_outputs import aggregate_spectral_output_tables
from radar.spectral_coverage import (
    COVERAGE_TABLE_ID,
    coverage_blocks_required_spectra,
    spectral_coverage_table,
)
from radar.core.display_units import seconds_for_mission_years
from radar.core.log import LogLevel
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig
from radar.core.result import (
    NORMATIVE_RELEASE_COMPONENT,
    CalculationResult,
    ComponentStatus,
    InputDataInfo,
    ModelInfo,
)
from radar.core.types import AssessmentMode, Particle, RadiationSource
from radar.core.units import Unit
from radar.model_registry import SourceModelRegistration, source_model_bundle_for_selection, verify_erb_runtime
from radar.pipelines.dose import (
    DosePipelineIncompleteError,
    DosePipelineResult,
    calculate_dose_pipeline_from_products,
    diagnostic_let_products_by_thickness_from_pipeline_results,
    shielded_products_by_thickness_from_pipeline_results,
)
from radar.pipelines.erb import ERB_PIPELINE_COMPONENT, ErbPipelineResult
from radar.pipelines.execution import (
    MissionPipelines,
    MissionRun,
    resolve_mission,
    calculate_erb_pipeline_for_config,
    calculate_gcr_pipeline_for_config,
    calculate_sep_pipeline_for_config,
)
from radar.pipelines.gcr import GCR_PIPELINE_COMPONENT, GcrPipelineResult
from radar.pipelines.sep import SEP_PIPELINE_COMPONENT, SepPipelineResult
from radar.project_transport import ProjectHzeSelection
from radar.shielding.resources import proton_table_identity
from radar.shielding.hze_policy import (
    HzeTransportOptions, SrimHzeTransportOptions, resolve_hze_transport,
)
from radar.solar_activity.model import build_calculation_solar_activity
from radar.output_tables import (
    OutputTable,
    OutputTableColumn,
    OutputTableKind,
    output_table_from_rows,
)
from radar.single_event_effects import (
    SingleEventEffectContribution,
    SingleEventEffectMechanism,
    SingleEventEffectPoint,
)
from radar.standard_output_tables import (
    DoseByThicknessPoint,
    SourceContribution,
    dose_by_thickness_output_table,
    single_event_effects_output_table,
    source_contribution_output_table,
)

_SOURCE_COMPONENT_TITLES: dict[RadiationSource, str] = {
    RadiationSource.SEP: "СКЛ",
    RadiationSource.GCR: "ГКЛ",
    RadiationSource.ERB: "ЕРПЗ",
}

SINGLE_EVENT_EFFECTS_COMPONENT = "single_event_effects"


def _source_component_title(source: RadiationSource) -> str:
    """Return Russian calculation component title."""

    return _SOURCE_COMPONENT_TITLES[source]


def _model_info_from_registration(
    registration: SourceModelRegistration,
) -> ModelInfo:
    """Return model information for a registered source model."""

    model = registration.model_class()
    metadata = model.metadata

    return ModelInfo(
        name=metadata.name,
        version=metadata.version,
        status="численная часть не реализована",
        source=metadata.document,
    )


def _set_placeholder_source_state(
    result: CalculationResult,
    registration: SourceModelRegistration,
) -> CalculationResult:
    """Add placeholder state for one source model."""

    component = _source_component_title(registration.source)
    model_info = _model_info_from_registration(registration)

    result = result.set_model_info(model_info)
    result = result.set_component_status(component, ComponentStatus.SKIPPED)
    return result.add_log_entry(
        LogLevel.WARNING,
        component,
        "Численная модель пока не реализована; добавлены только сведения о модели.",
        {
            "model": model_info.name,
            "document": model_info.source,
            "version": model_info.version,
        },
    )


def _merge_calculation_result(
    result: CalculationResult,
    additional: CalculationResult,
) -> CalculationResult:
    """Merge one calculation result into another."""

    for log_entry in additional.log.entries:
        result = result.add_log_entry(
            level=log_entry.level,
            stage=log_entry.stage,
            message=log_entry.message,
            details=dict(log_entry.details),
        )

    for status_entry in additional.component_statuses:
        result = result.set_component_status(
            component=status_entry.component,
            status=status_entry.status,
        )

    for model in additional.model_info:
        result = result.set_model_info(model)

    for info in additional.input_data_info:
        result = result.set_input_data_info(info)

    for table in additional.output_tables:
        result = result.set_output_table(table)

    return result


def _set_sep_pipeline_source_state(
    result: CalculationResult,
    config: CalculationConfig,
    *,
    srim_hze: SrimHzeTransportOptions | None = None,
    hze_transport: HzeTransportOptions | None = None,
    mission: MissionPipelines | None = None,
) -> tuple[CalculationResult, SepPipelineResult]:
    """Run the configured SEP pipeline and register it as the SEP source state."""

    if mission is not None:
        pipeline_result = mission.sep()
    elif hze_transport is not None:
        pipeline_result = calculate_sep_pipeline_for_config(config, hze_transport=hze_transport)
    else:
        pipeline_result = (
            calculate_sep_pipeline_for_config(config)
            if srim_hze is None
            else calculate_sep_pipeline_for_config(config, srim_hze=srim_hze)
        )

    result = _merge_calculation_result(
        result=result,
        additional=pipeline_result.calculation_result,
    )
    pipeline_status = pipeline_result.calculation_result.component_status(
        SEP_PIPELINE_COMPONENT
    )
    result = result.set_component_status(
        component=_source_component_title(RadiationSource.SEP),
        status=pipeline_status,
    )

    result = result.add_log_entry(
        LogLevel.INFO,
        _source_component_title(RadiationSource.SEP),
        "SEP pipeline finished execution.",
        {
            "status": pipeline_status.value,
            "source_products": str(len(pipeline_result.source_products)),
            "on_orbit_products": str(len(pipeline_result.on_orbit_products)),
            "shielded_products": str(len(pipeline_result.shielded_products)),
            "let_products": str(len(pipeline_result.let_products)),
        },
    )

    return result, pipeline_result


def _set_gcr_pipeline_source_state(
    result: CalculationResult,
    config: CalculationConfig,
    *,
    srim_hze: SrimHzeTransportOptions | None = None,
    hze_transport: HzeTransportOptions | None = None,
    mission: MissionPipelines | None = None,
) -> tuple[CalculationResult, GcrPipelineResult]:
    """Run the configured GCR pipeline and register it as the GCR source state."""

    if mission is not None:
        pipeline_result = mission.gcr()
    elif hze_transport is not None:
        pipeline_result = calculate_gcr_pipeline_for_config(config, hze_transport=hze_transport)
    else:
        pipeline_result = (
            calculate_gcr_pipeline_for_config(config)
            if srim_hze is None
            else calculate_gcr_pipeline_for_config(config, srim_hze=srim_hze)
        )

    result = _merge_calculation_result(
        result=result,
        additional=pipeline_result.calculation_result,
    )
    pipeline_status = pipeline_result.calculation_result.component_status(
        GCR_PIPELINE_COMPONENT
    )
    result = result.set_component_status(
        component=_source_component_title(RadiationSource.GCR),
        status=pipeline_status,
    )

    result = result.add_log_entry(
        LogLevel.INFO,
        _source_component_title(RadiationSource.GCR),
        "GCR pipeline finished execution.",
        {
            "status": pipeline_status.value,
            "source_products": str(len(pipeline_result.source_products)),
            "on_orbit_products": str(len(pipeline_result.on_orbit_products)),
            "shielded_products": str(len(pipeline_result.shielded_products)),
            "let_products": str(len(pipeline_result.let_products)),
        },
    )

    return result, pipeline_result


def _set_erb_pipeline_source_state(
    result: CalculationResult,
    config: CalculationConfig,
    mission: MissionPipelines | None = None,
) -> tuple[CalculationResult, ErbPipelineResult]:
    """Run the configured ERB pipeline and register it as the ERB source state."""

    pipeline_result = mission.erb() if mission else calculate_erb_pipeline_for_config(config)

    electron_on_orbit_products = tuple(
        product
        for product in pipeline_result.on_orbit_products
        if product.spectrum.particle is Particle.ELECTRON
    )
    electron_shielded_products = tuple(
        product
        for product in pipeline_result.shielded_products
        if product.spectrum.particle is Particle.ELECTRON
    )

    electron_shielding_status = (
        "calculated_primary_csda" if electron_shielded_products else "not_calculated"
    )

    result = _merge_calculation_result(
        result=result,
        additional=pipeline_result.calculation_result,
    )
    pipeline_status = pipeline_result.calculation_result.component_status(
        ERB_PIPELINE_COMPONENT
    )
    result = result.set_component_status(
        component=_source_component_title(RadiationSource.ERB),
        status=pipeline_status,
    )
    result = result.add_log_entry(
        LogLevel.INFO,
        _source_component_title(RadiationSource.ERB),
        "ERB pipeline finished execution.",
        {
            "status": pipeline_status.value,
            "on_orbit_products": str(len(pipeline_result.on_orbit_products)),
            "shielded_products": str(len(pipeline_result.shielded_products)),
            "electron_on_orbit_products": str(len(electron_on_orbit_products)),
            "electron_shielded_products": str(len(electron_shielded_products)),
            "output_tables": str(len(pipeline_result.calculation_result.output_tables)),
        },
    )

    if electron_on_orbit_products:
        result = result.add_log_entry(
            LogLevel.WARNING,
            _source_component_title(RadiationSource.ERB),
            (
                "\u0421\u043f\u0435\u043a\u0442\u0440\u044b \u044d\u043b\u0435\u043a\u0442\u0440\u043e\u043d\u043e\u0432 \u0437\u0430 \u0437\u0430\u0449\u0438\u0442\u043e\u0439 \u0440\u0430\u0441\u0441\u0447\u0438\u0442\u0430\u043d\u044b CSDA \u0431\u0435\u0437 "
                "\u043f\u0435\u0440\u0435\u043d\u043e\u0441\u0430 \u0442\u043e\u0440\u043c\u043e\u0437\u043d\u043e\u0433\u043e \u0438\u0437\u043b\u0443\u0447\u0435\u043d\u0438\u044f \u0438 \u0432\u0442\u043e\u0440\u0438\u0447\u043d\u044b\u0445 \u0447\u0430\u0441\u0442\u0438\u0446. "
                "\u0414\u043e\u0437\u0430 \u044d\u043b\u0435\u043a\u0442\u0440\u043e\u043d\u043e\u0432 \u0415\u0420\u041f\u0417 \u0440\u0430\u0441\u0441\u0447\u0438\u0442\u044b\u0432\u0430\u0435\u0442\u0441\u044f \u043e\u0442\u0434\u0435\u043b\u044c\u043d\u043e \u0447\u0435\u0440\u0435\u0437 "
                "SHIELDOSE-2 \u043f\u043e on-orbit \u0441\u043f\u0435\u043a\u0442\u0440\u0443."
            ),
            {
                "electron_shielding_status": electron_shielding_status,
                "bremsstrahlung_transport_status": ("not_included_in_spectrum_transport"),
                "electron_dose_status": ("calculated_by_shieldose2_in_dose_pipeline"),
                "single_event_effects_status": "not_calculated",
            },
        )

    return result, pipeline_result


def _set_solar_activity_state(
    result: CalculationResult,
    config: CalculationConfig,
) -> CalculationResult:
    """Add OST solar activity data used by this calculation."""

    solar_activity = build_calculation_solar_activity(config)

    result = result.set_input_data_info(
        InputDataInfo(
            name="СА",
            source=solar_activity.source,
            table_id=solar_activity.table_id,
            values=(
                ("level", config.mission.solar_activity_level.value),
                (
                    "cycle_years",
                    ", ".join(str(year) for year in solar_activity.cycle_years),
                ),
                (
                    "wolf_numbers",
                    ", ".join(f"{value:g}" for value in solar_activity.wolf_numbers),
                ),
                ("reference_start_year", str(solar_activity.reference_start_year)),
                ("reference_cycle_number", str(solar_activity.reference_cycle_number)),
                ("wolf_number_version", solar_activity.wolf_number_version),
                ("monthly_policy", solar_activity.monthly_policy),
                ("anchor_basis", solar_activity.anchor_basis),
            ),
        )
    )

    return result.add_log_entry(
        LogLevel.INFO,
        "СА",
        (
            "Числа Вольфа по таблице Г.1 ОСТ: "
            f"{', '.join(f'{value:g}' for value in solar_activity.wolf_numbers)}"
        ),
        {
            "cycle_years": ", ".join(str(year) for year in solar_activity.cycle_years),
            "level": config.mission.solar_activity_level.value,
            "table": solar_activity.table_id,
            "reference_start_year": str(solar_activity.reference_start_year),
            "reference_cycle_number": str(solar_activity.reference_cycle_number),
            "wolf_number_version": solar_activity.wolf_number_version,
            "monthly_policy": solar_activity.monthly_policy,
            "anchor_basis": solar_activity.anchor_basis,
            "mission_month_count": str(solar_activity.mission_month_count),
        },
    )


def _placeholder_dose_table(config: CalculationConfig) -> OutputTable:
    """Return zero dose-by-thickness table for placeholder execution."""

    return dose_by_thickness_output_table(
        table_id="dose_by_thickness",
        title="Доза по толщине защиты",
        points=tuple(
            DoseByThicknessPoint(
                thickness_g_cm2=thickness,
                value=0.0,
            )
            for thickness in config.shielding.thicknesses_g_cm2
        ),
        dose_quantity=config.dose_quantity,
        value_unit=config.dose_unit,
        metadata={
            "status": "placeholder",
            "shield_geometry": config.shielding.geometry.value,
        },
    )


def _placeholder_source_contribution_table(config: CalculationConfig) -> OutputTable:
    """Return zero source-contribution table for placeholder execution."""

    return source_contribution_output_table(
        table_id="source_contributions",
        title="Вклады источников излучения",
        contributions=(
            SourceContribution(source=RadiationSource.SEP, value=0.0),
            SourceContribution(source=RadiationSource.GCR, value=0.0),
            SourceContribution(source=RadiationSource.ERB, value=0.0),
        ),
        value_title="Значение",
        value_unit=config.dose_unit,
        metadata={
            "status": "placeholder",
            "dose_quantity": config.dose_quantity.value,
        },
    )


def _dose_by_thickness_table(
    *,
    config: CalculationConfig,
    dose_result: DosePipelineResult,
) -> OutputTable:
    """Return calculated dose-by-thickness output table."""

    return dose_by_thickness_output_table(
        table_id="dose_by_thickness",
        title="\u0414\u043e\u0437\u0430 \u043f\u043e \u0442\u043e\u043b\u0449\u0438\u043d\u0435 \u0437\u0430\u0449\u0438\u0442\u044b",
        points=tuple(
            DoseByThicknessPoint(
                thickness_g_cm2=total.thickness_g_cm2,
                value=total.included_total_rad,
            )
            for total in dose_result.totals_by_thickness
        ),
        dose_quantity=config.dose_quantity,
        value_unit=config.dose_unit,
        metadata={
            "status": "calculated",
            "shield_geometry": config.shielding.geometry.value,
            "model": dose_result.model,
            "version": dose_result.version,
            "included_components": ",".join(
                sorted({component.component for component in dose_result.included_components})
            ),
            "optional_let_dose_calculated": str(bool(dose_result.optional_components)).lower(),
            "optional_let_dose_included_in_total": "false",
        },
    )


def _source_contribution_table(
    *,
    config: CalculationConfig,
    dose_result: DosePipelineResult,
) -> OutputTable:
    """Return calculated source contribution output table at maximum thickness."""

    if dose_result.totals_by_thickness:
        reference_thickness = max(
            total.thickness_g_cm2 for total in dose_result.totals_by_thickness
        )
    else:
        reference_thickness = max(config.shielding.thicknesses_g_cm2)

    values_by_source = {
        RadiationSource.SEP: 0.0,
        RadiationSource.GCR: 0.0,
        RadiationSource.ERB: 0.0,
    }

    for component in dose_result.included_components:
        if component.thickness_g_cm2 == reference_thickness:
            values_by_source[component.source] += component.dose_rad

    total = sum(values_by_source.values())

    contributions = tuple(
        SourceContribution(
            source=source,
            value=value,
            share_percent=(100.0 * value / total) if total > 0.0 else 0.0,
        )
        for source, value in values_by_source.items()
    )

    return source_contribution_output_table(
        table_id="source_contributions",
        title="\u0412\u043a\u043b\u0430\u0434\u044b \u0438\u0441\u0442\u043e\u0447\u043d\u0438\u043a\u043e\u0432 \u0438\u0437\u043b\u0443\u0447\u0435\u043d\u0438\u044f \u0432 \u0434\u043e\u0437\u0443",
        contributions=contributions,
        value_title="\u041d\u0430\u043a\u043e\u043f\u043b\u0435\u043d\u043d\u0430\u044f \u0434\u043e\u0437\u0430",
        value_unit=config.dose_unit,
        metadata={
            "status": "calculated",
            "dose_quantity": config.dose_quantity.value,
            "reference_thickness_g_cm2": f"{reference_thickness:g}",
            "aggregation": "included_components_at_reference_thickness",
            "model": dose_result.model,
            "version": dose_result.version,
            "optional_let_dose_included_in_total": "false",
        },
    )


def _dose_components_table(
    *,
    dose_result: DosePipelineResult,
) -> OutputTable:
    """Return detailed dose component table."""

    return output_table_from_rows(
        table_id="dose_components",
        title="\u041a\u043e\u043c\u043f\u043e\u043d\u0435\u043d\u0442\u044b \u0434\u043e\u0437\u044b",
        kind=OutputTableKind.DOSE,
        columns=(
            OutputTableColumn(
                key="thickness_g_cm2",
                title="\u0422\u043e\u043b\u0449\u0438\u043d\u0430 \u0437\u0430\u0449\u0438\u0442\u044b",
                unit=Unit.THICKNESS.value,
            ),
            OutputTableColumn(
                key="source",
                title="\u0418\u0441\u0442\u043e\u0447\u043d\u0438\u043a",
            ),
            OutputTableColumn(
                key="component",
                title="\u041a\u043e\u043c\u043f\u043e\u043d\u0435\u043d\u0442\u0430",
            ),
            OutputTableColumn(
                key="dose_rad",
                title="\u0414\u043e\u0437\u0430",
                unit=Unit.RAD.value,
            ),
            OutputTableColumn(
                key="included_in_total",
                title="\u0412\u043a\u043b\u044e\u0447\u0435\u043d\u043e \u0432 \u0438\u0442\u043e\u0433",
            ),
            OutputTableColumn(
                key="product_kind",
                title="Product kind",
            ),
            OutputTableColumn(
                key="particle",
                title="Particle",
            ),
            OutputTableColumn(
                key="model",
                title="Dose model",
            ),
        ),
        rows=tuple(
            {
                "thickness_g_cm2": component.thickness_g_cm2,
                "source": _source_component_title(component.source),
                "component": component.component,
                "dose_rad": component.dose_rad,
                "included_in_total": component.included_in_total,
                "product_kind": component.product.kind.value,
                "particle": component.product.spectrum.particle.value,
                "model": component.model,
            }
            for component in sorted(
                dose_result.components,
                key=lambda item: (
                    item.thickness_g_cm2,
                    item.source.value,
                    item.component,
                    item.product.kind.value,
                ),
            )
        ),
        metadata={
            "status": "calculated",
            "model": dose_result.model,
            "version": dose_result.version,
            "optional_let_dose_included_in_total": "false",
        },
    )


def _set_dose_pipeline_state(
    *,
    result: CalculationResult,
    config: CalculationConfig,
    sep_pipeline_result: SepPipelineResult | None,
    gcr_pipeline_result: GcrPipelineResult | None,
    erb_pipeline_result: ErbPipelineResult | None,
) -> CalculationResult:
    """Calculate dose pipeline and attach final dose output tables."""

    component = "dose_pipeline"
    result = result.set_component_status(component, ComponentStatus.NOT_STARTED)

    if config.assessment_mode is AssessmentMode.PEAK:
        result = result.set_component_status(component, ComponentStatus.SKIPPED)
        return result.add_log_entry(
            LogLevel.WARNING,
            component,
            "Расчёт мощности дозы не выполнен: пиковый dose-rate backend ещё не реализован.",
            {
                "assessment_mode": config.assessment_mode.value,
                "status": "explicitly_unavailable",
                "safety_rule": "mission_fluence_is_never_relabelled_as_rad_per_second",
            },
        )

    # Keep the optional reference out of package initialization and PEAK runs.
    from radar.proton_si_support_output import (
        erb_electron_assessment_issues, prepare_proton_dose_assessment,
    )

    grouped = shielded_products_by_thickness_from_pipeline_results(
        sep_result=sep_pipeline_result, gcr_result=gcr_pipeline_result, erb_result=erb_pipeline_result,
    )
    duration = seconds_for_mission_years(config.mission.lifetime_years)
    checked = prepare_proton_dose_assessment(
        thicknesses_g_cm2=config.shielding.thicknesses_g_cm2,
        products_by_thickness=grouped, mission_duration_s=duration,
    )
    result = result.set_output_table(checked.report)
    electrons = () if erb_pipeline_result is None else erb_pipeline_result.on_orbit_products
    try:
        reasons = checked.refusal_reasons + erb_electron_assessment_issues(
            electrons, mission_duration_s=duration,
        )
        if reasons:
            raise DosePipelineIncompleteError(*reasons)
        # Consume the exact product mapping and the working table just checked;
        # low-level subset calculations remain available outside this boundary.
        assert checked.working_table is not None
        dose_result = calculate_dose_pipeline_from_products(
            thicknesses_g_cm2=config.shielding.thicknesses_g_cm2,
            erb_on_orbit_products=electrons, shielded_products_by_thickness=grouped,
            let_products_by_thickness=diagnostic_let_products_by_thickness_from_pipeline_results(
                sep_result=sep_pipeline_result, gcr_result=gcr_pipeline_result,
            ),
            proton_si_let_table=checked.working_table,
        )
    except DosePipelineIncompleteError as exc:
        result = result.set_component_status(component, ComponentStatus.INCOMPLETE)
        return result.add_log_entry(
            LogLevel.WARNING,
            component,
            "The complete accumulated dose was not emitted; required dose inputs are incomplete.",
            {
                "status": "incomplete",
                "reasons": "; ".join(exc.incomplete_reasons),
            },
        )

    result = result.set_model_info(
        ModelInfo(
            name=dose_result.model,
            version=dose_result.version,
            status="calculated",
            source="RADAR dose backends",
        )
    )
    result = result.set_output_table(
        _dose_by_thickness_table(
            config=config,
            dose_result=dose_result,
        )
    )
    result = result.set_output_table(
        _source_contribution_table(
            config=config,
            dose_result=dose_result,
        )
    )
    result = result.set_output_table(_dose_components_table(dose_result=dose_result))
    result = result.set_component_status(component, ComponentStatus.COMPLETED)

    return result.add_log_entry(
        LogLevel.INFO,
        component,
        "\u0420\u0430\u0441\u0447\u0451\u0442 \u0434\u043e\u0437\u044b \u0432\u044b\u043f\u043e\u043b\u043d\u0435\u043d \u0447\u0435\u0440\u0435\u0437 dose pipeline.",
        {
            "components": str(len(dose_result.components)),
            "included_components": str(len(dose_result.included_components)),
            "optional_components": str(len(dose_result.optional_components)),
            "thickness_count": str(len(dose_result.totals_by_thickness)),
        },
    )


def _placeholder_single_event_effects_table(config: CalculationConfig) -> OutputTable:
    """Return zero single event effect table for placeholder execution."""

    mechanisms = tuple(SingleEventEffectMechanism)

    return single_event_effects_output_table(
        table_id="single_event_effects",
        title="Одиночные эффекты по толщине защиты",
        points=tuple(
            SingleEventEffectPoint(
                thickness_g_cm2=thickness,
                contributions=tuple(
                    SingleEventEffectContribution(
                        mechanism=mechanism,
                        event_rate_per_day=0.0,
                        expected_events=0.0,
                    )
                    for mechanism in mechanisms
                ),
            )
            for thickness in config.shielding.thicknesses_g_cm2
        ),
        metadata={
            "status": "placeholder",
        },
    )


def _set_normative_release_state(
    *,
    result: CalculationResult,
    profile: MethodologyProfile,
    sep_pipeline_result: SepPipelineResult | None,
    gcr_pipeline_result: GcrPipelineResult | None,
    erb_pipeline_result: ErbPipelineResult | None,
    hze_transport: HzeTransportOptions | None = None,
) -> CalculationResult:
    """Validate whether the complete calculation may be issued normatively."""

    reasons: list[str] = []

    if result.has_errors():
        reasons.append("the calculation contains errors or failed components")
    if result.config.methodology.profile is not profile:
        reasons.append("release profile does not match calculation profile")
    if any(("status", "placeholder") in table.metadata for table in result.output_tables):
        reasons.append("output tables contain placeholders")
    tables = {table.table_id: table for table in result.output_tables if table.rows}
    for required in (COVERAGE_TABLE_ID, "dose_by_thickness", SINGLE_EVENT_EFFECTS_COMPONENT):
        if required not in tables:
            reasons.append(f"required output table {required} is absent or empty")

    if profile is not MethodologyProfile.OST_134_1044_2007:
        reasons.append(
            f"methodology profile {profile.value} is experimental and is not "
            "approved for normative release"
        )
    else:
        from radar.data.audit import (
            AuditSeverity,
            DataAuditScope,
            audit_normative_resources,
        )

        try:
            audit_report = audit_normative_resources(
                strict=True,
                scope=DataAuditScope.for_profile(profile),
                hze_transport=hze_transport,
            )
        except (FileNotFoundError, ValueError) as exc:
            reasons.append(f"normative-resource audit could not be completed: {exc}")
        else:
            if not audit_report.release_ready:
                blocking_paths = ", ".join(
                    dict.fromkeys(
                        finding.path
                        for finding in audit_report.findings
                        if finding.severity is AuditSeverity.ERROR
                    )
                )
                reasons.append(
                    "normative-resource audit for profile "
                    f"{profile.value} failed with {audit_report.error_count} error(s)"
                    + (f": {blocking_paths}" if blocking_paths else "")
                )

    pipelines = (
        ("SEP", SEP_PIPELINE_COMPONENT, sep_pipeline_result),
        ("GCR", GCR_PIPELINE_COMPONENT, gcr_pipeline_result),
        ("ERB", ERB_PIPELINE_COMPONENT, erb_pipeline_result),
    )

    for source, component, pipeline_result in pipelines:
        if result.component_status(component) is not ComponentStatus.COMPLETED:
            reasons.append(f"{source} pipeline is not complete")
        if pipeline_result is None:
            reasons.append(f"{source} pipeline result is absent")
            continue

        try:
            release_products = pipeline_result.production_release_products()
        except ValueError as exc:
            reasons.append(f"{source}: {exc}")
            continue

        if not release_products:
            reasons.append(f"{source}: no release products were selected")

    if result.component_status("dose_pipeline") is not ComponentStatus.COMPLETED:
        reasons.append("dose calculation is not complete for the selected assessment mode")

    if result.component_status(COVERAGE_TABLE_ID) is not ComponentStatus.COMPLETED or (
        COVERAGE_TABLE_ID in tables and coverage_blocks_required_spectra(tables[COVERAGE_TABLE_ID])
    ):
        reasons.append("required spectral outputs are incomplete; see required_spectral_coverage")

    if (
        result.component_status(SINGLE_EVENT_EFFECTS_COMPONENT)
        is not ComponentStatus.COMPLETED
    ):
        reasons.append("single-event-effect calculation is a placeholder")

    if reasons:
        result = result.set_component_status(
            NORMATIVE_RELEASE_COMPONENT,
            ComponentStatus.INCOMPLETE,
        )
        return result.add_log_entry(
            LogLevel.WARNING,
            NORMATIVE_RELEASE_COMPONENT,
            "Calculation is diagnostic only and is not eligible for normative release.",
            {"reasons": " | ".join(dict.fromkeys(reasons))},
        )

    return result.add_log_entry(
        LogLevel.INFO,
        NORMATIVE_RELEASE_COMPONENT,
        "Normative-release validation completed.",
    )._mark_release_validated()


def execute_calculation(
    config: CalculationConfig,
    *,
    srim_hze: SrimHzeTransportOptions | None = None,
    hze_transport: HzeTransportOptions | None = None,
    mission: MissionRun | None = None,
) -> CalculationResult:
    """Execute RADAR calculation plumbing.

    SEP, GCR and ERB source pipelines are calculated through configured
    pipeline execution. Dose output tables are calculated from the source
    pipeline products. SEE remains explicitly deferred. The OST and engineering
    profiles share one authenticated CATIMA dataset per run. Selecting a
    transport model never grants normative release.
    """

    verify_erb_runtime(config)

    selected = resolve_hze_transport(
        srim_hze=srim_hze, hze_transport=hze_transport, profile=config.methodology.profile,
    )
    if srim_hze is None:
        hze_transport = selected
    mission = resolve_mission(config, mission)
    bound = mission.bind(config, selected) if mission else None
    selection = {} if selected is None else {
        "hze_selection": json.dumps(ProjectHzeSelection.from_options(selected).snapshot())
    }

    result = CalculationResult(config=config)
    result = result.add_log_entry(
        LogLevel.INFO,
        "\u0437\u0430\u043f\u0443\u0441\u043a \u0440\u0430\u0441\u0447\u0451\u0442\u0430",
        "\u041d\u0430\u0447\u0430\u0442 \u0432\u0440\u0435\u043c\u0435\u043d\u043d\u044b\u0439 \u0437\u0430\u043f\u0443\u0441\u043a \u0440\u0430\u0441\u0447\u0451\u0442\u0430.",
        {
            "profile": config.methodology.profile.value,
            "kp": str(config.kp),
            "proton_stopping": proton_table_identity(),
            **(mission.details() if mission else {}),
            **selection,
        },
    )

    result = _set_solar_activity_state(result, config)

    bundle = source_model_bundle_for_selection(config.source_model_selection)

    sep_pipeline_result: SepPipelineResult | None = None
    gcr_pipeline_result: GcrPipelineResult | None = None
    erb_pipeline_result: ErbPipelineResult | None = None

    for registration in bundle.registrations:
        if registration.source is RadiationSource.SEP:
            if hze_transport is not None:
                result, sep_pipeline_result = _set_sep_pipeline_source_state(
                    result, config, hze_transport=hze_transport, mission=bound,
                )
                continue
            result, sep_pipeline_result = (
                _set_sep_pipeline_source_state(result, config)
                if srim_hze is None
                else _set_sep_pipeline_source_state(result, config, srim_hze=srim_hze)
            )
            continue

        if registration.source is RadiationSource.GCR:
            if hze_transport is not None:
                result, gcr_pipeline_result = _set_gcr_pipeline_source_state(
                    result, config, hze_transport=hze_transport, mission=bound,
                )
                continue
            result, gcr_pipeline_result = (
                _set_gcr_pipeline_source_state(result, config)
                if srim_hze is None
                else _set_gcr_pipeline_source_state(result, config, srim_hze=srim_hze)
            )
            continue

        if registration.source is RadiationSource.ERB:
            result, erb_pipeline_result = (
                _set_erb_pipeline_source_state(result, config)
                if bound is None
                else _set_erb_pipeline_source_state(result, config, mission=bound)
            )
            continue

        result = _set_placeholder_source_state(result, registration)

    for table in aggregate_spectral_output_tables(
        config, sep=sep_pipeline_result, gcr=gcr_pipeline_result, erb=erb_pipeline_result,
    ):
        result = result.set_output_table(table)
    coverage = spectral_coverage_table(result)
    result = result.set_output_table(coverage).set_component_status(
        coverage.table_id,
        ComponentStatus.INCOMPLETE if coverage_blocks_required_spectra(coverage)
        else ComponentStatus.COMPLETED,
    )

    result = _set_dose_pipeline_state(
        result=result,
        config=config,
        sep_pipeline_result=sep_pipeline_result,
        gcr_pipeline_result=gcr_pipeline_result,
        erb_pipeline_result=erb_pipeline_result,
    )
    result = result.set_output_table(_placeholder_single_event_effects_table(config))
    result = result.set_component_status(
        SINGLE_EVENT_EFFECTS_COMPONENT,
        ComponentStatus.INCOMPLETE,
    )
    dose_pipeline_status = result.component_status("dose_pipeline")
    result = result.add_log_entry(
        LogLevel.WARNING,
        "\u0432\u044b\u0445\u043e\u0434\u043d\u044b\u0435 \u0442\u0430\u0431\u043b\u0438\u0446\u044b",
        "Available output tables and the temporary single-event-effects table were produced.",
        {
            "tables": str(len(result.output_tables)),
            "dose_pipeline_status": dose_pipeline_status.value,
            "single_event_effects_status": "placeholder",
        },
    )
    # Any later edit would invalidate the live release decision.
    return _set_normative_release_state(
        result=result,
        profile=config.methodology.profile,
        hze_transport=selected,
        sep_pipeline_result=sep_pipeline_result,
        gcr_pipeline_result=gcr_pipeline_result,
        erb_pipeline_result=erb_pipeline_result,
    )
