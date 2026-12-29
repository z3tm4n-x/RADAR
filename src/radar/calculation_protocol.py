"""Calculation input protocol."""

from __future__ import annotations

from dataclasses import dataclass

from radar.core.profiles import MethodologyProfile, SourceModelFamily
from radar.core.project import CalculationConfig
from radar.core.types import AssessmentMode
from radar.project_metadata import PROJECT_PROGRAM_NAME, PROJECT_SCHEMA_VERSION
from radar.version import __version__


@dataclass(frozen=True)
class CalculationProtocolEntry:
    """Calculation protocol entry."""

    section: str
    parameter: str
    value: str


_METHODOLOGY_PROFILE_TITLES: dict[MethodologyProfile, str] = {
    MethodologyProfile.OST_134_1044_2007: "ОСТ 134-1044-2007",
    MethodologyProfile.OST_WITH_GOST_SEP: "ОСТ 134-1044-2007 + ГОСТ СКЛ",
    MethodologyProfile.OST_WITH_GOST_GCR: "ОСТ 134-1044-2007 + ГОСТ ГКЛ",
    MethodologyProfile.OST_WITH_GOST_SEP_GCR: (
        "ОСТ 134-1044-2007 + ГОСТ СКЛ + ГОСТ ГКЛ"
    ),
    MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN: (
        "ОСТ 134-1044-2007 + ЕРПЗ AE8/AP8, L Мак-Илвейна (экспериментальный)"
    ),
    MethodologyProfile.OST_WITH_IRENE_ERB: "Инженерный: ОСТ для СКЛ/ГКЛ, IRENE для ЕРПЗ",
    MethodologyProfile.CUSTOM: "Пользовательская методика",
}

_SOURCE_MODEL_FAMILY_TITLES: dict[SourceModelFamily, str] = {
    SourceModelFamily.OST_134_1044_2007: "ОСТ 134-1044-2007",
    SourceModelFamily.GOST_SEP: "ГОСТ СКЛ",
    SourceModelFamily.GOST_GCR: "ГОСТ ГКЛ",
    SourceModelFamily.AE8_AP8_MCILWAIN: "AE8/AP8, L Мак-Илвейна, JC60 и GSFC 12/66",
    SourceModelFamily.IRENE_AE9_AP9: "IRENE AE9/AP9 (локальный расчёт, Mean)",
    SourceModelFamily.CUSTOM: "Пользовательская модель",
}

_SOLAR_ACTIVITY_TITLES: dict[str, str] = {
    "minimum": "минимальный уровень цикла",
    "mean": "средний уровень цикла",
    "maximum": "максимальный уровень цикла",
}

_ORBIT_TYPE_TITLES: dict[str, str] = {
    "circular": "круговая",
    "elliptic": "эллиптическая",
}

_SHIELD_GEOMETRY_TITLES: dict[str, str] = {
    "sphere": "сферическая",
}

_DOSE_QUANTITY_TITLES: dict[str, str] = {
    "absorbed_dose": "поглощённая доза",
    "dose_rate": "мощность поглощённой дозы",
}


def methodology_profile_title(profile: MethodologyProfile) -> str:
    """Return Russian title for methodology profile."""

    return _METHODOLOGY_PROFILE_TITLES.get(profile, profile.value)


def assessment_mode_title(mode: AssessmentMode) -> str:
    """Display names only; serialized mode identifiers remain unchanged."""
    return {
        AssessmentMode.PEAK: "Максимальный поток",
        AssessmentMode.CUMULATIVE: "Флюенс",
    }[mode]


def source_model_family_title(model_family: SourceModelFamily) -> str:
    """Return Russian title for source model family."""

    return _SOURCE_MODEL_FAMILY_TITLES.get(model_family, model_family.value)


def gcr_model_title(family: SourceModelFamily) -> str:
    title = source_model_family_title(family)
    if family in (SourceModelFamily.OST_134_1044_2007, SourceModelFamily.GOST_GCR):
        title += " (основная компонента); НЭК и АКЛ — по приложению В ОСТ 134-1044-2007"
    return title


def spectral_settings_lines(config: CalculationConfig, *, monthly: bool = True) -> list[str]:
    """Share the interpretation between the CLI and the readable protocol."""
    lines = [
        f"Режим расчёта: {assessment_mode_title(config.assessment_mode)}",
        f"Kp: {config.kp} (постоянный сценарий для СКЛ и ГКЛ, не прогноз)",
    ]
    if config.mission_grid_v3 or config.source_model_selection.gcr_model_family in (
        SourceModelFamily.OST_134_1044_2007, SourceModelFamily.GOST_GCR,
    ):
        lines.append("СКЛ: среднее проникновение на орбиту за САС.")
        lines.append("ГКЛ: поток и проникновение совмещены по модельным месяцам."
                     if monthly else "ГКЛ: архивный результат без отметки помесячного доступа.")
        if monthly:
            lines.append("Тень Земли: сфера (не буквальная Ж.9); Ж.6: 24 равномерных часа.")
        if config.assessment_mode is AssessmentMode.PEAK:
            lines.append("СКЛ: статистический максимум; ГКЛ: максимум по модельным месяцам.")
    if config.assessment_mode is AssessmentMode.PEAK:
        lines.append("Максимумы по каналам в секунду, не одновременный максимум на орбите.")
    else:
        lines.append("Флюенс за САС, без деления на длительность миссии.")
    return lines


def erb_model_title(family: SourceModelFamily) -> str:
    """Name the belt implementation, not just its parent model family."""
    if family is SourceModelFamily.OST_134_1044_2007:
        return "ОСТ 134-1044-2007 (приложения А, Д, Е; архивный профиль)"
    if family is SourceModelFamily.AE8_AP8:
        return "AE8/AP8 RADBELT (экспериментальный, не таблицы ОСТ)"
    if family is SourceModelFamily.AE8_AP8_MCILWAIN:
        return source_model_family_title(family) + " (RADBELT, не таблицы ОСТ)"
    return source_model_family_title(family)


def _title_from_value(titles: dict[str, str], value: str) -> str:
    """Return Russian title for saved value."""

    return titles.get(value, value)


def _bool_title(value: bool) -> str:
    """Return Russian boolean title."""

    return "да" if value else "нет"


def _float_title(value: float) -> str:
    """Return compact floating-point title."""

    return f"{value:g}"


def _float_sequence_title(values: tuple[float, ...]) -> str:
    """Return compact floating-point sequence title."""

    return ", ".join(_float_title(value) for value in values)


def _entry(section: str, parameter: str, value: object) -> CalculationProtocolEntry:
    """Create calculation protocol entry."""

    return CalculationProtocolEntry(
        section=section,
        parameter=parameter,
        value=str(value),
    )


def calculation_protocol_entries(
    config: CalculationConfig,
    *,
    schema_version: str = PROJECT_SCHEMA_VERSION,
    program_version: str = __version__,
) -> tuple[CalculationProtocolEntry, ...]:
    """Return calculation input protocol entries."""

    methodology = config.methodology
    profile_spec = methodology.profile_spec
    source_selection = config.source_model_selection

    return (
        _entry("Программа", "Название программы", PROJECT_PROGRAM_NAME),
        _entry("Программа", "Версия программы", program_version),
        _entry("Программа", "Версия схемы файла проекта", schema_version),
        _entry(
            "Методика расчёта",
            "Профиль методики",
            methodology_profile_title(methodology.profile),
        ),
        _entry(
            "Методика расчёта",
            "Использованные документы",
            "; ".join(profile_spec.documents),
        ),
        _entry(
            "Методика расчёта",
            "Расчёт электронов ГКЛ",
            _bool_title(methodology.calculate_gcr_electrons),
        ),
        _entry(
            "Методика расчёта",
            "Учёт тормозного излучения",
            _bool_title(methodology.include_bremsstrahlung),
        ),
        _entry(
            "Методика расчёта",
            "Диагностический суммарный ЛПЭ протоны+ТЗЧ",
            _bool_title(methodology.include_protons_in_let),
        ),
        _entry(
            "Модели источников излучения",
            "СКЛ",
            source_model_family_title(source_selection.sep_model_family),
        ),
        _entry(
            "Модели источников излучения",
            "ГКЛ",
            source_model_family_title(source_selection.gcr_model_family),
        ),
        _entry(
            "Модели источников излучения",
            "ЕРПЗ",
            source_model_family_title(source_selection.erb_model_family),
        ),
        _entry("Миссия", "Год запуска", config.mission.launch_year),
        _entry("Миссия", "Срок активного существования, лет", config.mission.lifetime_years),
        _entry(
            "Миссия",
            "Уровень цикла СА",
            _title_from_value(
                _SOLAR_ACTIVITY_TITLES,
                config.mission.solar_activity_level.value,
            ),
        ),
        _entry(
            "Миссия",
            "Вероятность превышения потока СКЛ",
            _float_title(config.mission.sep_exceedance_probability),
        ),
        _entry(
            "Орбита",
            "Тип орбиты",
            _title_from_value(_ORBIT_TYPE_TITLES, config.orbit.orbit_type.value),
        ),
        _entry(
            "Орбита",
            "Высота перигея, км",
            _float_title(config.orbit.perigee_altitude_km),
        ),
        _entry(
            "Орбита",
            "Высота апогея, км",
            _float_title(config.orbit.apogee_altitude_km),
        ),
        _entry(
            "Орбита",
            "Наклонение, град",
            _float_title(config.orbit.inclination_deg),
        ),
        _entry(
            "Орбита",
            "Аргумент перигея, град",
            _float_title(config.orbit.argument_of_perigee_deg),
        ),
        _entry(
            "Защита",
            "Геометрия защиты",
            _title_from_value(_SHIELD_GEOMETRY_TITLES, config.shielding.geometry.value),
        ),
        _entry(
            "Защита",
            "Толщины защиты, г/см²",
            _float_sequence_title(config.shielding.thicknesses_g_cm2),
        ),
        *((_entry("ЕРПЗ ОСТ", "Е.1: начальная долгота узла, °", config.ost_erb_longitude_deg),
           _entry("ЕРПЗ ОСТ", "Е.1: отрезков на виток",
                  config.ost_erb_steps_per_orbit or "по формуле Е.1"))
          if config.ost_erb_longitude_deg is not None else ()),
        *((_entry("ЕРПЗ IRENE", "Охват времени Mean", "весь САС, включая неполный виток"),)
          if config.irene_full_mission else ()),
        *((_entry("ЕРПЗ IRENE", "Охват времени Mean",
                  "быстрая оценка по выборке витков за САС; отклонение до 10% не гарантировано"),)
          if config.irene_fast else ()),
        *((_entry("ЕРПЗ IRENE", "Исходных ячеек в интервале (до)", config.irene_fast_group),)
          if config.irene_fast_group != 1 else ()),
        *((_entry("Параметры расчёта", "Сетки миссии",
                  "v3, СКЛ и ГКЛ — уровень 2; IRENE — выборка, уровень 1; вторичные протоны GL4"
                  if config.irene_fast else "v3, уровень 2; вторичные протоны GL4"),)
          if config.mission_grid_v3 else ()),
        _entry("Параметры расчёта", "Kp", config.kp),
        _entry(
            "Параметры расчёта",
            "Дозовая величина",
            _title_from_value(_DOSE_QUANTITY_TITLES, config.dose_quantity.value),
        ),
        _entry("Параметры расчёта", "Единица измерения дозы", config.dose_unit.value),
    )


def calculation_protocol_snapshot(
    config: CalculationConfig, *, schema_version: str = PROJECT_SCHEMA_VERSION,
    program_version: str = __version__,
) -> tuple[dict[str, str], ...]:
    """Return JSON-compatible calculation protocol representation."""

    return tuple(
        {
            "section": entry.section,
            "parameter": entry.parameter,
            "value": entry.value,
        }
        for entry in calculation_protocol_entries(
            config, schema_version=schema_version, program_version=program_version,
        )
    )


def calculation_protocol_text(config: CalculationConfig) -> str:
    """Return human-readable calculation protocol."""

    lines: list[str] = []
    current_section = ""

    for entry in calculation_protocol_entries(config):
        if entry.parameter == "Тип орбиты":
            continue  # Derived from the two heights; retained in the file protocol.
        if entry.section != current_section:
            current_section = entry.section
            if lines:
                lines.append("")
            lines.append(current_section)
        # Keep the exact project protocol snapshot readable by older versions.
        value = entry.value
        if entry.parameter == "ЕРПЗ":
            value = erb_model_title(config.source_model_selection.erb_model_family)
        elif entry.parameter == "ГКЛ":
            value = gcr_model_title(config.source_model_selection.gcr_model_family)
        elif entry.parameter == "Kp":
            lines.extend(spectral_settings_lines(config))
            continue
        lines.append(f"{entry.parameter}: {value}")

    return "\n".join(lines)
