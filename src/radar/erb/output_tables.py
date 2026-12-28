"""ERB output table builders.

Dose, bremsstrahlung, and single-event-effect output tables are intentionally
not constructed here. They are deferred until the corresponding physical
models are available.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import isfinite

from radar.core.products import SpectrumProduct
from radar.core.spectra import Spectrum1D
from radar.core.source_products import validate_product_allowed_for_source
from radar.core.types import AssessmentMode, Particle, RadiationSource, SpectrumQuantity
from radar.erb.proton_let import ErbProtonLetDiagnostic
from radar.erb.shielding import ErbElectronShieldingResult, ErbProtonShieldingResult
from radar.output_tables import OutputTable, spectrum_output_table
from radar.proton_let_tables import proton_let_diagnostic_output_table

ERB_OUTPUT_LOCATION_ON_ORBIT = "on_orbit"
ERB_OUTPUT_LOCATION_BEHIND_SHIELDING = "behind_shield"
ERB_OUTPUT_SHIELDING_NOT_APPLIED = "not_applied"
ERB_OUTPUT_SHIELDING_APPLIED = "applied"
ERB_OUTPUT_SHIELD_MATERIAL_AL = "Al"
ERB_OUTPUT_SHIELD_GEOMETRY_CENTERED_SPHERICAL_SHELL = "centered_spherical_shell"
ERB_OUTPUT_DOSE_STATUS_NOT_CALCULATED = "not_calculated"
ERB_OUTPUT_SINGLE_EVENT_EFFECTS_STATUS_NOT_CALCULATED = "not_calculated"
ERB_OUTPUT_DOSE_SEE_DEFERRED_REASON = "deferred_until_erb_shielding_dose_see"

_PARTICLE_TITLES: dict[Particle, str] = {
    Particle.PROTON: "\u041f\u0440\u043e\u0442\u043e\u043d\u044b",
    Particle.ELECTRON: "\u042d\u043b\u0435\u043a\u0442\u0440\u043e\u043d\u044b",
}


def _table_id_token(value: str) -> str:
    return (
        value.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("+", "_")
        .replace(":", "_")
    )


def _particle_title(particle: Particle) -> str:
    try:
        return _PARTICLE_TITLES[particle]
    except KeyError as exc:
        msg = f"Unsupported ERB output particle: {particle!r}."
        raise ValueError(msg) from exc


def _metadata_with(
    base: Mapping[str, str],
    extra: Mapping[str, str],
) -> dict[str, str]:
    metadata = dict(base)
    metadata.update(extra)
    return metadata


def _orbit_support(spectrum: Spectrum1D) -> dict[str, str]:
    """Keep the upstream coverage visible even in a shielded table."""
    for step in spectrum.transformation_chain:
        if step.name == "ost_erb_appendix_a_orbit_spectrum":
            return {k: v for k, v in step.parameters
                    if k.startswith(("appendix_e_", "track_"))}
        elif step.name == "ae8_ap8_orbit_spectrum":
            return {k: v for k, v in step.parameters if k.startswith("radbelt_")}
        elif step.name == "irene_orbit_spectrum":
            return {k: v for k, v in step.parameters if k.startswith("irene_")}
    return {}


def _trace_qualifier(metadata: Mapping[str, str]) -> str:
    if metadata.get("appendix_e_support") == "unavailable":
        return " (нет данных Е.3; нули не являются оценкой потока)"
    if metadata.get("appendix_e_support") == "partial_contribution":
        return " (только вклад участков с данными по Е.3)"
    if "irene_operator" in metadata:
        note = {
            "fast_mission_time_weighted_mean": "быстрая оценка среднего Mean по выборке витков",
            "fast_mission_sampled_mean_map_envelope": "быстрая оценка поканальных максимумов Mean по выборке витков",
            "fast_mission_flux_time_integral": "быстрая оценка флюенса за САС по выборке витков",
            "mission_time_weighted_mean": "среднее Mean по времени за весь САС",
            "mission_sampled_mean_map_envelope": (
                "поканальные максимумы Mean по сетке за весь САС, не одновременный спектр"
            ),
            "mission_flux_time_integral": "интеграл Mean по времени за весь САС",
            "sampled_mean_map_envelope": "огибающая Mean за первые 10 витков, не экстремум за САС",
            "stationary_window_mean_times_mission_seconds": (
                "экстраполяция первых 10 витков на САС, представительность не подтверждена"
            ),
        }.get(metadata["irene_operator"], "среднее за первые 10 витков")
        if metadata.get("irene_window") == "representative_turns":
            note += f" ({metadata['irene_selected_turns']} из {metadata['irene_complete_turns']})"
        total = metadata["irene_total_samples"]
        if "irene_flux_samples" in metadata:
            count = metadata["irene_flux_samples"]
            lm = metadata["irene_lm_positive_90"]
            extra = metadata.get("irene_peak_extra_samples")
            refine = f"; уточнение пика: +{extra} точек" if extra else ""
            return f" (IRENE: {note}; поток {count}/{total} точек; Lm > 0 при 90°: {lm}/{total}{refine})"
        n = metadata["irene_valid_samples"]  # Historical Mean v1.
        return f" (IRENE: {note}; допустимый Lm в {n} из {total} точек)"
    if "radbelt_required_maps" in metadata:
        if metadata["radbelt_trace_support"] == "unavailable":
            return " (нет допустимых координат карт; нули не являются оценкой потока)"
        issues = []
        if metadata["radbelt_trace_support"] == "partial_contribution":
            issues.append(
                f"полный набор карт в {metadata['radbelt_valid_samples']} "
                f"из {metadata['radbelt_total_samples']} точек по координатам"
            )
            if "radbelt_joint_time_fraction" in metadata:
                issues.append(f"доля по времени: {float(metadata['radbelt_joint_time_fraction']):.2%}")
        if "radbelt_peak_extra_samples" in metadata:
            issues.append(f"уточнение пика: +{metadata['radbelt_peak_extra_samples']} точек")
        if metadata.get("radbelt_map_support") in ("limited", "unavailable"):
            issues.append("неполное покрытие карт; нули не подтверждают отсутствие потока")
        if "radbelt_edge_peak_bins_zero_based" in metadata:
            issues.append("есть пики с граничной обработкой карт")
        if "radbelt_unavailable_bins_zero_based" in metadata:
            issues.append("есть недоступные каналы; нули не являются оценкой потока")
        return " (" + "; ".join(issues) + ")" if issues else ""
    if metadata.get("radbelt_trace_support") == "unavailable":
        return " (нет успешных трасс; нули не являются оценкой потока)"
    if metadata.get("radbelt_trace_support") == "partial_contribution":
        count = metadata["radbelt_valid_samples"]
        total = metadata["radbelt_total_samples"]
        return f" (неполные данные: успешных трасс {count} из {total})"
    return ""


def _product_metadata(product: SpectrumProduct) -> dict[str, str]:
    spectrum = product.spectrum

    metadata = {
        "stage": "source_model",
        **_orbit_support(spectrum),
        "shielding": ERB_OUTPUT_SHIELDING_NOT_APPLIED,
        "product_kind": product.kind.value,
        "spectrum_quantity": spectrum.quantity.value,
        "dose_status": ERB_OUTPUT_DOSE_STATUS_NOT_CALCULATED,
        "single_event_effects_status": (
            ERB_OUTPUT_SINGLE_EVENT_EFFECTS_STATUS_NOT_CALCULATED
        ),
        "dose_see_dependency": ERB_OUTPUT_DOSE_SEE_DEFERRED_REASON,
    }
    if spectrum.location is None:
        metadata["location"] = ERB_OUTPUT_LOCATION_ON_ORBIT
    return metadata


def _product_table_id(product: SpectrumProduct) -> str:
    spectrum = product.spectrum

    return (
        f"erb_{_table_id_token(spectrum.particle.value)}_"
        f"{_table_id_token(product.kind.value)}_"
        f"{_table_id_token(spectrum.quantity.value)}_on_orbit"
    )


def erb_product_output_tables(
    products: Sequence[SpectrumProduct],
) -> tuple[OutputTable, ...]:
    """Return ERB on-orbit product spectrum tables before shielding."""

    if not products:
        msg = "ERB output tables require at least one product."
        raise ValueError(msg)

    tables: list[OutputTable] = []

    for product in products:
        validate_product_allowed_for_source(
            product=product,
            source=RadiationSource.ERB,
        )

        spectrum = product.spectrum
        product_metadata = _product_metadata(product)
        qualifier = _trace_qualifier(product_metadata)
        tables.append(
            spectrum_output_table(
                table_id=_product_table_id(product),
                title=(
                    f"\u0415\u0420\u041f\u0417. {_particle_title(spectrum.particle)}. "
                    f"{product.kind.value}. \u0421\u043f\u0435\u043a\u0442\u0440 "
                    f"\u043d\u0430 \u043e\u0440\u0431\u0438\u0442\u0435 "
                    f"\u0434\u043e \u0437\u0430\u0449\u0438\u0442\u044b{qualifier}"
                ),
                spectrum=spectrum,
                metadata=_metadata_with(
                    product_metadata,
                    {
                        "shielding_material": "none",
                    },
                ),
            )
        )

    return tuple(tables)


def _format_float(value: float) -> str:
    if not isfinite(value):
        msg = "ERB output table metadata float value must be finite."
        raise ValueError(msg)

    return f"{value:.12g}"


def _shielding_metadata(
    *,
    result: ErbProtonShieldingResult | ErbElectronShieldingResult,
    component: str,
) -> dict[str, str]:
    metadata = {
        "stage": "shielding",
        "shielding": ERB_OUTPUT_SHIELDING_APPLIED,
        "shield_material": ERB_OUTPUT_SHIELD_MATERIAL_AL,
        "shield_geometry": ERB_OUTPUT_SHIELD_GEOMETRY_CENTERED_SPHERICAL_SHELL,
        "thickness_g_cm2": _format_float(result.thickness_g_cm2),
        "component": component,
        "dose_status": ERB_OUTPUT_DOSE_STATUS_NOT_CALCULATED,
        "single_event_effects_status": (
            ERB_OUTPUT_SINGLE_EVENT_EFFECTS_STATUS_NOT_CALCULATED
        ),
        "dose_see_dependency": ERB_OUTPUT_DOSE_SEE_DEFERRED_REASON,
    }

    output_spectrum = (
        result.total
        if isinstance(result, ErbProtonShieldingResult)
        else result.primary
    )
    metadata.update(_orbit_support(output_spectrum))
    if output_spectrum.location is None:
        metadata["location"] = ERB_OUTPUT_LOCATION_BEHIND_SHIELDING

    if isinstance(result, ErbProtonShieldingResult):
        metadata.update(
            {
                "nonelastic_survival": str(result.nonelastic_survival).lower(),
                "secondary_protons": str(result.secondary_protons).lower(),
            }
        )
    else:
        metadata.update(
            {
                "electron_transport": "primary_csda",
                "bremsstrahlung_transport": "not_included",
                "secondary_particles": "not_included",
            }
        )

    return metadata


def erb_electron_shielding_output_tables(
    result: ErbElectronShieldingResult,
) -> tuple[OutputTable, ...]:
    """Return ERB primary electron behind-shielding energy spectrum table."""

    return (
        spectrum_output_table(
            table_id="erb_electron_primary_energy_behind_al",
            title=(
                "ЕРПЗ. Электроны за Al-защитой. Первичный CSDA-спектр"
                + _trace_qualifier(_orbit_support(result.primary))
            ),
            spectrum=result.primary,
            metadata=_shielding_metadata(result=result, component="primary_csda"),
        ),
    )



def erb_proton_let_output_table(
    result: ErbProtonShieldingResult,
    diagnostic: ErbProtonLetDiagnostic,
) -> OutputTable:
    """Keep unknown LET distinct from zero and out of dose/SEE products."""
    table = proton_let_diagnostic_output_table(
        table_id="erb_proton_let_behind_al", diagnostic=diagnostic, source=RadiationSource.ERB,
        thickness=result.thickness_g_cm2,
        mode=(AssessmentMode.CUMULATIVE if result.total.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
              else AssessmentMode.PEAK),
        metadata={**_shielding_metadata(result=result, component="proton_let_diagnostic"),
                  "input_component": "erb_proton_total_energy_behind_al"},
    )
    support = _orbit_support(result.total)
    if ("appendix_e_support" in support or "radbelt_map_support" in support
            or support.get("irene_window") in ("full_mission", "representative_turns")):
        return replace(table, title=table.title + _trace_qualifier(support))
    return table


def erb_proton_shielding_output_tables(
    result: ErbProtonShieldingResult,
    *,
    include_components: bool = False,
) -> tuple[OutputTable, ...]:
    """Return ERB proton behind-shielding energy spectrum tables."""

    qualifier = _trace_qualifier(_orbit_support(result.total))
    tables = [
        spectrum_output_table(
            table_id="erb_proton_total_energy_behind_al",
            title=(
                "\u0415\u0420\u041f\u0417. \u041f\u0440\u043e\u0442\u043e\u043d\u044b "
                "\u0437\u0430 Al-\u0437\u0430\u0449\u0438\u0442\u043e\u0439. "
                "\u041f\u043e\u043b\u043d\u044b\u0439 "
                "\u044d\u043d\u0435\u0440\u0433\u0435\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0439 "
                "\u0441\u043f\u0435\u043a\u0442\u0440"
            ) + qualifier,
            spectrum=result.total,
            metadata=_shielding_metadata(result=result, component="total"),
        )
    ]

    if include_components:
        tables.extend(
            (
                spectrum_output_table(
                    table_id="erb_proton_primary_energy_behind_al",
                    title=(
                        "\u0415\u0420\u041f\u0417. \u041f\u0440\u043e\u0442\u043e\u043d\u044b "
                        "\u0437\u0430 Al-\u0437\u0430\u0449\u0438\u0442\u043e\u0439. "
                        "\u041f\u0435\u0440\u0432\u0438\u0447\u043d\u044b\u0439 "
                        "CSDA-\u0441\u043f\u0435\u043a\u0442\u0440"
                    ) + qualifier,
                    spectrum=result.primary,
                    metadata=_shielding_metadata(result=result, component="primary_csda"),
                ),
                spectrum_output_table(
                    table_id="erb_proton_primary_survived_energy_behind_al",
                    title=(
                        "\u0415\u0420\u041f\u0417. \u041f\u0440\u043e\u0442\u043e\u043d\u044b "
                        "\u0437\u0430 Al-\u0437\u0430\u0449\u0438\u0442\u043e\u0439. "
                        "\u041f\u0435\u0440\u0432\u0438\u0447\u043d\u044b\u0439 "
                        "\u0441\u043f\u0435\u043a\u0442\u0440 "
                        "\u0441 survival"
                    ) + qualifier,
                    spectrum=result.primary_survived,
                    metadata=_shielding_metadata(
                        result=result,
                        component="primary_survived",
                    ),
                ),
                spectrum_output_table(
                    table_id="erb_proton_secondary_energy_behind_al",
                    title=(
                        "\u0415\u0420\u041f\u0417. \u041f\u0440\u043e\u0442\u043e\u043d\u044b "
                        "\u0437\u0430 Al-\u0437\u0430\u0449\u0438\u0442\u043e\u0439. "
                        "\u0412\u0442\u043e\u0440\u0438\u0447\u043d\u044b\u0439 "
                        "\u0441\u043f\u0435\u043a\u0442\u0440"
                    ) + qualifier,
                    spectrum=result.secondary,
                    metadata=_shielding_metadata(result=result, component="secondary"),
                ),
            )
        )

    return tuple(tables)

