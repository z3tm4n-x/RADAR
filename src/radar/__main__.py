"""Command line entry point for RADAR."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import BrokenExecutor
from io import TextIOWrapper
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from radar.calculation_protocol import (
    assessment_mode_title, erb_model_title, gcr_model_title, spectral_settings_lines,
)
from radar.core.constants import DEFAULT_KP, DEFAULT_SEP_EXCEEDANCE_PROBABILITY
from radar.core.profiles import (
    DEFAULT_CATIMA_PROFILES, DEFAULT_ENGINEERING_PROFILE, DEFAULT_METHODOLOGY_PROFILE,
    ERB_PROJECT_PROFILES, MethodologyProfile,
)
from radar.core.project import (
    CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig, ShieldingConfig,
    fast_irene_group,
)
from radar.erb.irbem import IrbemError
from radar.erb.irene_cli import IreneError
from radar.core.result import ComponentStatus, InputDataInfo
from radar.core.types import AssessmentMode, DoseQuantity, OrbitType, SolarActivityLevel
from radar.core.units import Unit
from radar.output_tables import TableCell
from radar.project_file import ProjectFile
from radar.project_io import calculate_project_file, read_project_file, save_project_file
from radar.pipelines.execution import MissionRun
from radar.geomagnetic.ost_mission import MONTHLY_ACCESS_POLICY
from radar.shielding.mission_gl4 import MissionGL4
from radar.proton_si_support_output import SUPPORT_TABLE_ID
from radar.shielding.hze_policy import CatimaHzeTransportOptions
from radar.spectral_coverage import COVERAGE_TABLE_ID

_GEO_ALTITUDE_KM = 35786.0

# Never reinterpret commands saved before --erb-model existed.
_LEGACY_PROFILES = {
    "ost": DEFAULT_METHODOLOGY_PROFILE,
    "engineering": DEFAULT_ENGINEERING_PROFILE,
}

_SOLAR_CYCLE_LEVEL_TITLES: dict[SolarActivityLevel, str] = {
    SolarActivityLevel.MINIMUM: "минимальный уровень цикла",
    SolarActivityLevel.MEAN: "средний уровень цикла",
    SolarActivityLevel.MAXIMUM: "максимальный уровень цикла",
}

_INPUT_DATA_VALUE_TITLES: dict[str, str] = {
    "level": "Уровень цикла СА",
    "cycle_years": "Годы цикла СА",
    "wolf_numbers": "Числа Вольфа",
}


def _solar_cycle_level_title(level: SolarActivityLevel) -> str:
    """Return OST-style solar cycle level title."""

    return _SOLAR_CYCLE_LEVEL_TITLES[level]


def _mode_code(value: str) -> str:
    normalized = value.strip().casefold()
    for mode in AssessmentMode:
        if normalized in (mode.value, assessment_mode_title(mode).casefold()):
            return mode.value
    raise argparse.ArgumentTypeError("Выберите «Максимальный поток» (peak) или «Флюенс» (cumulative).")


def _print_spectral_settings(config: CalculationConfig, *, monthly: bool = True) -> None:
    print(f"ГКЛ: {gcr_model_title(config.source_model_selection.gcr_model_family)}")
    for line in spectral_settings_lines(config, monthly=monthly):
        print(line)


def _input_data_value_title(key: str) -> str:
    """Return Russian title for an input data value key."""

    return _INPUT_DATA_VALUE_TITLES.get(key, key)


def _input_data_value_text(key: str, value: str) -> str:
    """Return display text for an input data value."""

    if key == "level":
        try:
            return _solar_cycle_level_title(SolarActivityLevel(value))
        except ValueError:
            return value

    return value


def _print_input_data_info(info: InputDataInfo) -> None:
    """Print calculation input data information."""

    print(f"Исходные данные расчёта: {info.name}")
    print(f"  Документ: {info.source}")
    print(f"  Таблица: {info.table_id}")

    for key, value in info.values:
        print(f"  {_input_data_value_title(key)}: {_input_data_value_text(key, value)}")

def _build_argument_parser() -> argparse.ArgumentParser:
    """Create RADAR command line argument parser."""

    parser = argparse.ArgumentParser(
        prog="python -m radar",
        description="Командный запуск RADAR.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="проверить целостность расчёта без пересчёта")
    verify.add_argument("input", type=Path)

    init_parser = subparsers.add_parser(
        "init",
        help="создать входной файл проекта RADAR",
    )
    init_parser.add_argument("--overwrite", action="store_true", help="разрешить замену файла проекта")
    init_parser.add_argument(
        "output",
        type=Path,
        help="создаваемый файл проекта RADAR",
    )
    init_parser.add_argument(
        "--launch-year",
        type=int,
        required=True,
        help="год начала миссии",
    )
    init_parser.add_argument(
        "--lifetime-years",
        type=int,
        required=True,
        help="длительность миссии, лет",
    )

    init_parser.add_argument(
        "--sep-exceedance-probability",
        type=float,
        default=DEFAULT_SEP_EXCEEDANCE_PROBABILITY,
        help="вероятность превышения потока СКЛ; по умолчанию 0.1",
    )
    belts = init_parser.add_mutually_exclusive_group()
    belts.add_argument(
        "--erb-model",
        action="append",
        type=str.upper,
        choices=tuple(ERB_PROJECT_PROFILES),
        help="ЕРПЗ: AE9/AP9 в локальной IRENE (по умолчанию) или "
             "оригинальные карты AE8/AP8 RADBELT. СКЛ и ГКЛ — по ОСТ в обоих вариантах.",
    )
    belts.add_argument(
        "--profile", action="append", choices=tuple(_LEGACY_PROFILES), help=argparse.SUPPRESS,
    )
    window = init_parser.add_mutually_exclusive_group()
    window.add_argument(
        "--irene-full-mission", action="store_true",
        help="AE9/AP9: подробно считать Mean на всех витках за САС (может занять несколько часов)",
    )
    window.add_argument(
        "--irene-fast", action="store_true",
        help="AE9/AP9: выборка витков за САС (по умолчанию); допуск 10%% не гарантирован",
    )
    window.add_argument(
        "--irene-preview", action="store_true",
        help="AE9/AP9: только обзор первых 10 витков, не полный расчёт миссии",
    )
    init_parser.add_argument(
        "--assessment-mode",
        type=_mode_code,
        choices=tuple(mode.value for mode in AssessmentMode),
        default=AssessmentMode.CUMULATIVE.value,
        help="Максимальный поток (peak) или Флюенс за САС (cumulative, по умолчанию)",
    )
    init_parser.add_argument(
        "--solar-cycle-level",
        "--solar-activity",
        dest="solar_activity",
        choices=tuple(level.value for level in SolarActivityLevel),
        default=SolarActivityLevel.MEAN.value,
        help="уровень цикла СА: minimum, mean или maximum",
    )
    init_parser.add_argument(
        "--orbit",
        choices=("geo", "circular", "elliptic", "elliptical"),
        help=argparse.SUPPRESS,  # Legacy command lines only.
    )
    init_parser.add_argument(
        "--altitude-km",
        type=float,
        default=None,
        help="одинаковые высоты перигея и апогея, км (вместо пары высот; по умолчанию 35786)",
    )
    init_parser.add_argument(
        "--inclination-deg",
        type=float,
        default=0.0,
        help="наклонение орбиты, град",
    )
    init_parser.add_argument(
        "--perigee-km",
        type=float,
        default=None,
        help="высота перигея, км; задаётся вместе с --apogee-km",
    )
    init_parser.add_argument(
        "--apogee-km",
        type=float,
        default=None,
        help="высота апогея, км; задаётся вместе с --perigee-km",
    )
    init_parser.add_argument(
        "--argument-of-perigee-deg",
        type=float,
        default=0.0,
        help="аргумент перигея эллиптической орбиты, град; по умолчанию 0",
    )
    init_parser.add_argument(
        "--ost-erb-longitude-deg",
        type=float,
        help=argparse.SUPPRESS,
    )
    init_parser.add_argument(
        "--ost-erb-steps-per-orbit",
        type=int,
        help=argparse.SUPPRESS,
    )
    init_parser.add_argument(
        "--kp",
        type=int,
        default=DEFAULT_KP,
        help="постоянный сценарий Kp для СКЛ и ГКЛ, целое 0–9; "
             "по умолчанию %(default)s (допущение RADAR, не требование ОСТ)",
    )

    init_parser.add_argument(
        "--shield-thickness",
        dest="shield_thicknesses",
        action="append",
        type=float,
        default=None,
        help=(
            "толщина сферической алюминиевой защиты, г/см²; "
            "можно указать несколько раз"
        ),
    )

    prepare = subparsers.add_parser(
        "prepare-gl4", help="заранее рассчитать отклики GL4 для защит проекта",
    )
    prepare.add_argument("input", type=Path, help="исходный проект на штатных сетках")

    run_parser = subparsers.add_parser(
        "run",
        help="прочитать файл проекта RADAR, выполнить расчёт и сохранить результат",
    )
    run_parser.add_argument(
        "input",
        type=Path,
        help="входной файл проекта RADAR",
    )
    run_parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="новый результат; по умолчанию <имя>.result.json рядом с исходным проектом",
    )
    run_parser.add_argument("--overwrite", action="store_true", help="явно разрешить замену результата")
    run_parser.add_argument(
        "--let-threshold", action="append", type=float, metavar="L",
        help="добавить точный порог ЛПЭ ТЗЧ в Si (МэВ·см²/мг) до пересчёта; можно повторять",
    )
    run_parser.add_argument(
        "--catima-hze-bundle", type=Path, default=None,
        help="явный комплект вместо штатной CATIMA для переноса ТЗЧ; нужен SHA256",
    )
    run_parser.add_argument(
        "--catima-hze-sha256", default=None,
        help="ожидаемый SHA256 пакета CATIMA; нужен --catima-hze-bundle",
    )

    run_parser.add_argument("--cache-dir", type=Path, help="доверенная локальная папка для повторного расчёта")
    precision = run_parser.add_mutually_exclusive_group()
    precision.add_argument("--irene-fast", action="store_const", const=True, dest="irene_fast",
                           help="быстрая оценка AE9/AP9 в новом --output")
    precision.add_argument("--irene-full-mission", action="store_const", const=False, dest="irene_fast",
                           help="подробный расчёт AE9/AP9 на всех витках в новом --output")
    run_parser.add_argument("--workers", type=int, choices=range(1, 7), help=(
        "AE8/AP8 и IRENE Mean за весь САС: лимит процессов, 1 — последовательно, по умолчанию до 6"
    ))
    run_parser.add_argument("--mission-gl4", type=Path, help="инженерный расчёт: отклики GL4")
    run_parser.add_argument(
        "--sphere-secondaries", action="store_true",
        help="проверка Р4: вторичные протоны в центре однородной сферы (только с отдельным --output)",
    )
    run_parser.add_argument("--mission-gl4-sha256", help="ожидаемый SHA256 откликов GL4")
    run_parser.add_argument("--irene-blocks", type=Path, help="повтор блоков полной миссии IRENE")
    run_parser.add_argument("--irene-blocks-sha256", help="ожидаемый SHA256 блоков IRENE")

    scenario = subparsers.add_parser(
        "irene", help="сценарий ЕРПЗ до и за защитой для проекта AE9/AP9",
    )
    scenario.add_argument("input", type=Path, help="файл проекта RADAR")
    runs = scenario.add_mutually_exclusive_group(required=True)
    runs.add_argument("--scenario", type=int, help="номер сценария IRENE: 1–999")
    runs.add_argument("--scenarios", type=int, help="ансамбль 1…N: 10–999 сценариев, рекомендуется 40")
    scenario.add_argument("--percentiles", nargs="+", type=int, help=(
        "для --scenarios: целые процентили ЕРПЗ, по умолчанию 50 90 95"
    ))
    scenario.add_argument("--check-convergence", action="store_true", help=(
        "сравнить процентили на N/4, N/2, N и двух половинах; N ≥ 40 и кратно 4"
    ))
    scenario.add_argument("--control-turns", type=int, help=(
        "только для --check-convergence: первые полные витки без пересчёта на САС"
    ))
    scenario.add_argument("--sample-turns", type=int, help=(
        "только cumulative: выборка полных витков, степень двойки; без флага — вся миссия"
    ))
    scenario.add_argument("--incident-only", action="store_true", help="только спектры до защиты")
    scenario.add_argument("--workers", type=int, choices=range(1, 5), help=(
        "параллельные задачи IRENE и переноса: 1 — последовательно, по умолчанию до 4"
    ))
    scenario.add_argument("--output", "-o", type=Path, required=True, help="новый JSON-отчёт")

    show_parser = subparsers.add_parser(
        "show",
        help="показать краткое описание файла проекта RADAR",
    )
    show_parser.add_argument(
        "input",
        type=Path,
        help="файл проекта RADAR",
    )
    show_detail = show_parser.add_mutually_exclusive_group()
    show_detail.add_argument("--list-tables", action="store_true", help="все идентификаторы таблиц")
    show_detail.add_argument(
        "--let-threshold", action="append", type=float, metavar="L",
        help="ТЗЧ СКЛ, ГКЛ и сумма при ЛПЭ ≥ L по всем защитам; можно повторять",
    )
    show_detail.add_argument(
        "--spectral-forms", type=Path,
        help="инженерные формы пяти спектров выбранного режима, новый файл JSON или JSON.gz",
    )
    show_detail.add_argument(
        "--proton-table", choices=("sep", "gcr", "erb"),
        help="таблица для ТЗ: дифференциальные спектры протонов СКЛ, ГКЛ или ЕРПЗ",
    )
    show_detail.add_argument(
        "--sep-ion-table", choices=("orbit", "energy", "let"),
        help="ТЗЧ СКЛ He–Ni: энергии на орбите либо энергии/ЛПЭ за защитой --al",
    )
    show_parser.add_argument("--al", type=float, help="толщина Al в г/см² для --sep-ion-table energy или let")
    show_parser.add_argument(
        "--tsv", type=Path, help="новый TSV для спектров, порогов или --spectral-coverage",
    )
    show_detail.add_argument(
        "--spectral-coverage", action="store_true",
        help="показать сохранённые спектральные выходы по ТЗ и причины неполноты, без пересчёта",
    )
    show_detail.add_argument(
        "--proton-dose-support", action="store_true",
        help="показать покрытие энергий таблицами торможения и частичную дозу протонов в Si",
    )

    return parser


def _orbit_from_init_args(args: argparse.Namespace) -> OrbitConfig:
    """Infer geometry from heights without changing old explicit --orbit commands."""
    has_pair = args.perigee_km is not None or args.apogee_km is not None
    legacy_ellipse = args.orbit in ("elliptic", "elliptical")
    if has_pair or legacy_ellipse:
        if args.orbit in ("geo", "circular") or args.altitude_km is not None:
            raise ValueError("Задайте либо пару высот, либо одну высоту через --altitude-km.")
        if args.perigee_km is None or args.apogee_km is None:
            raise ValueError("Для задания пары высот нужны одновременно --perigee-km и --apogee-km.")
        if args.perigee_km != args.apogee_km or legacy_ellipse:
            return OrbitConfig(
                orbit_type=OrbitType.ELLIPTIC,
                perigee_altitude_km=args.perigee_km,
                apogee_altitude_km=args.apogee_km,
                inclination_deg=args.inclination_deg,
                argument_of_perigee_deg=args.argument_of_perigee_deg,
            )
        altitude = args.perigee_km
    else:
        altitude = args.altitude_km
        if altitude is None:
            if args.orbit == "circular":
                raise ValueError("Для круговой орбиты укажите --altitude-km.")
            altitude = _GEO_ALTITUDE_KM
    if args.argument_of_perigee_deg != 0.0:
        raise ValueError("При равных высотах аргумент перигея должен быть нулевым.")
    return OrbitConfig.circular(altitude_km=altitude, inclination_deg=args.inclination_deg)


def _calculation_config_from_init_args(args: argparse.Namespace) -> CalculationConfig:
    """Create calculation configuration from init command arguments."""

    orbit = _orbit_from_init_args(args)

    shielding = (
        ShieldingConfig(thicknesses_g_cm2=tuple(args.shield_thicknesses))
        if args.shield_thicknesses is not None
        else ShieldingConfig()
    )

    assessment_mode = AssessmentMode(args.assessment_mode)
    dose_quantity = (
        DoseQuantity.DOSE_RATE
        if assessment_mode is AssessmentMode.PEAK
        else DoseQuantity.ACCUMULATED_DOSE
    )
    dose_unit = (
        Unit.RAD_PER_SECOND if assessment_mode is AssessmentMode.PEAK else Unit.RAD
    )

    if len(args.erb_model or args.profile or []) > 1:
        raise ValueError("Укажите одну модель ЕРПЗ: AE8/AP8 или AE9/AP9.")
    profile = DEFAULT_ENGINEERING_PROFILE
    if args.erb_model:
        profile = ERB_PROJECT_PROFILES[args.erb_model[0]]
    elif args.profile:
        profile = _LEGACY_PROFILES[args.profile[0]]
    if args.irene_preview and profile is not DEFAULT_ENGINEERING_PROFILE:
        raise ValueError("--irene-preview требует модель ЕРПЗ AE9/AP9.")
    # Apply the default only at creation, not to legacy --profile commands or saved projects.
    fast = args.irene_fast or (
        profile is DEFAULT_ENGINEERING_PROFILE and not args.profile
        and not args.irene_preview and not args.irene_full_mission
    )
    return CalculationConfig(
        mission=MissionConfig(
            launch_year=args.launch_year,
            lifetime_years=args.lifetime_years,
            solar_activity_level=SolarActivityLevel(args.solar_activity),
            sep_exceedance_probability=args.sep_exceedance_probability,
        ),
        orbit=orbit,
        methodology=MethodologyConfig(profile=profile),
        shielding=shielding,
        kp=args.kp,
        ost_erb_longitude_deg=args.ost_erb_longitude_deg,
        ost_erb_steps_per_orbit=args.ost_erb_steps_per_orbit,
        irene_full_mission=args.irene_full_mission,
        irene_fast=fast,
        irene_fast_group=fast_irene_group(orbit) if fast else 1,
        mission_grid_v3=not args.profile and not args.irene_preview,
        assessment_mode=assessment_mode,
        dose_quantity=dose_quantity,
        dose_unit=dose_unit,
    )


def _run_init_command(args: argparse.Namespace) -> int:
    """Run init command."""

    config = _calculation_config_from_init_args(args)
    from radar.model_registry import source_model_instances_for_pipeline_config
    from radar.sep.model import SepModelInput

    sep, _, _ = source_model_instances_for_pipeline_config(config)
    count, _, _ = sep.proton_inputs(SepModelInput(config.mission))
    q = config.mission.sep_exceedance_probability
    domain = "основной диапазон" if 0.01 <= q <= 0.5 else "расширение по таблицам, вне 0,01–0,5"
    print(f"СКЛ: n={count.expected_events:.8g}, q={q:g} ({domain}). Опоры флюенса и пика проверены.")
    project_file = save_project_file(args.output, config, replace_existing=args.overwrite)

    print(f"Файл проекта RADAR создан: {args.output}")
    _print_spectral_settings(config)
    print(f"ЕРПЗ: {erb_model_title(config.source_model_selection.erb_model_family)}")
    _print_irene_window(config)
    print(f"Версия схемы: {project_file.schema_version}")
    print(f"Дата создания: {project_file.created_at}")
    return 0


def _run_calculation_command(args: argparse.Namespace) -> int:
    """Run calculation command."""
    from radar.erb.workers import erb_workers
    from radar.local_cache import local_cache

    with local_cache(args.cache_dir), erb_workers(args.workers):
        return _run_project(args)


def _run_project(args: argparse.Namespace) -> int:
    if (args.catima_hze_bundle is None) != (args.catima_hze_sha256 is None):
        raise ValueError(
            "Укажите одновременно --catima-hze-bundle и --catima-hze-sha256."
        )
    if (args.mission_gl4 is None) != (args.mission_gl4_sha256 is None):
        raise ValueError("Укажите одновременно --mission-gl4 и --mission-gl4-sha256.")
    if (args.irene_blocks is None) != (args.irene_blocks_sha256 is None):
        raise ValueError("Укажите одновременно --irene-blocks и --irene-blocks-sha256.")
    if args.sphere_secondaries:
        if args.mission_gl4 is not None:
            raise ValueError("--sphere-secondaries несовместим с архивом --mission-gl4.")
        if args.output is None or args.output.exists() or args.output.resolve() == args.input.resolve():
            raise ValueError("--sphere-secondaries требует новый отдельный файл --output.")
    if args.irene_blocks is not None and args.mission_gl4 is None and not args.sphere_secondaries:
        raise ValueError("--irene-blocks требует --mission-gl4 или --sphere-secondaries.")
    if args.irene_fast is not None and args.output is None:
        raise ValueError("При смене точности IRENE нужен новый отдельный файл --output.")
    if args.output is None:
        args.output = args.input.with_name(args.input.stem + ".result.json")
    if args.output.exists() and not args.overwrite:
        raise ValueError("Файл результата уже существует. Укажите новый --output или --overwrite.")
    mission = None
    if args.irene_fast is not None:
        if args.mission_gl4 is not None or args.sphere_secondaries or args.catima_hze_bundle is not None:
            raise ValueError("Смену точности IRENE нельзя совмещать с заменой расчётных таблиц.")
    elif args.mission_gl4 is not None or args.sphere_secondaries:
        replay = None
        if args.irene_blocks is not None:
            from radar.erb.irene_replay import IreneBlockReplay

            replay = IreneBlockReplay(args.irene_blocks, args.irene_blocks_sha256)
        if args.sphere_secondaries:
            from radar.shielding.sphere_secondary import SphereMissionGL4

            response: MissionGL4 = SphereMissionGL4.for_config(read_project_file(args.input).calculation_config)
        else:
            response = MissionGL4.load(args.mission_gl4, args.mission_gl4_sha256)
        mission = MissionRun(response, replay)
    catima = None if args.catima_hze_bundle is None else CatimaHzeTransportOptions.from_bundle(
        args.catima_hze_bundle, expected_sha256=args.catima_hze_sha256,
    )
    project_file = calculate_project_file(
        args.input, output_path=args.output, hze_transport=catima, mission=mission,
        irene_fast=args.irene_fast, let_thresholds=tuple(args.let_threshold or ()),
        replace_existing=args.overwrite,
    )
    output_path = args.output or args.input

    print(f"Расчёт проекта RADAR сохранён: {output_path}")
    _print_spectral_settings(project_file.calculation_config)
    if args.sphere_secondaries:
        print("Р4: вторичные протоны в центре однородной сферы, диагностический расчёт.")
    if args.mission_gl4 is not None:
        print(f"Миссия GL4 (инженерная проверка), SHA256: {args.mission_gl4_sha256}")
    family = project_file.calculation_config.source_model_selection.erb_model_family
    print(f"ЕРПЗ: {erb_model_title(family)}")
    _print_ost_erb_coverage(project_file)
    print("Протоны: CATIMA (Al и Si), без нормативного допуска.")
    if project_file.hze_transport is not None:
        print(f"ТЗЧ: {project_file.hze_transport.name} (Al и Si), без нормативного допуска.")
    _print_irene_window(project_file.calculation_config)
    print(f"Версия схемы: {project_file.schema_version}")
    print(f"Дата создания: {project_file.created_at}")
    return 0


def _print_ost_erb_coverage(project_file: ProjectFile) -> None:
    """Only show recorded coverage, never recompute it for an old project."""
    result = project_file.calculation_result
    if result is None:
        return
    for table in result.output_tables:
        md = dict(table.metadata)
        if md.get("stage") != "source_model" or "appendix_e_support" not in md:
            continue
        particle = {"proton": "протоны", "electron": "электроны"}.get(md.get("particle", ""))
        if particle is None:
            continue
        track = "track_full_intervals" in md
        counts = [md.get(f"track_{k}_intervals" if track else f"appendix_e_{k}_points")
                  for k in ("full", "partial", "missing")]
        unit = "отрезки Е.1" if track else "точки"
        if all(counts):
            print(f"ЕРПЗ ОСТ, {particle}, {unit}: полные {counts[0]}, "
                  f"частичные {counts[1]}, без данных {counts[2]}.")
        if md["appendix_e_support"] != "covered":
            print(f"ЕРПЗ ОСТ, {particle}: INCOMPLETE. Пропуски не означают нулевой поток.")


def _print_irene_window(config: CalculationConfig) -> None:
    if config.methodology.profile is not DEFAULT_ENGINEERING_PROFILE:
        return
    if config.irene_fast:
        print("Быстрая оценка IRENE: выборка витков за САС.")
        if config.assessment_mode is AssessmentMode.PEAK:
            print("Пик ЕРПЗ: поканальные максимумы Mean по выборке и дополнительным пробам.")
            print("Максимумы разных энергий могут приходиться на разные моменты.")
        else:
            print("Флюенс ЕРПЗ: взвешенная сумма за САС, включая неполный виток.")
        print("Ориентир 10% не гарантирован. Для проверки используйте --irene-full-mission.")
        return
    if config.irene_full_mission:
        if config.assessment_mode is AssessmentMode.PEAK:
            print("Пик ЕРПЗ: поканальные максимумы Mean по сетке за весь САС, не прогноз экстремума.")
            print("Максимумы разных энергий могут приходиться на разные моменты.")
        else:
            print("Флюенс ЕРПЗ: интеграл Mean по времени за весь САС, включая неполный виток.")
        print("Расчётная орбита без манёвров и удержания долготы.")
        return
    print("Обзор IRENE: предварительная оценка, не полный расчёт миссии.")
    if config.assessment_mode is AssessmentMode.PEAK:
        print("Пик ЕРПЗ: огибающая Mean за первые 10 витков, не экстремум за САС.")
        print("Максимумы разных энергий могут приходиться на разные моменты.")
    else:
        print("Флюенс ЕРПЗ: среднее за первые 10 витков умножено на САС.")
        print("Представительность первых витков для всей миссии не подтверждена.")


def _print_project_summary(project_file: ProjectFile) -> None:
    """Print project file summary."""

    config = project_file.calculation_config
    result = project_file.calculation_result

    print(f"Программа: {project_file.program_name}")
    if result is not None:
        print(f"Алгоритм: {project_file.algorithm_id}. SHA256: {project_file.result_sha256}")
        pins = {k: v for entry in result.log.entries for k, v in entry.details}
        if "radbelt_spacepy_version" in pins:
            digest = pins.get("radbelt_irbem_sha256", "не записана")
            print(f"SpacePy {pins['radbelt_spacepy_version']}, IRBEM SHA256: {digest}")
        if "mission_gl4_sha256" in pins:
            grid = pins.get("mission_grid", "сетка неизвестна")
            print(f"Миссия GL4: {grid}, SHA256: {pins['mission_gl4_sha256']}")
            if "irene_blocks_sha256" in pins:
                print(f"Повтор блоков IRENE, SHA256: {pins['irene_blocks_sha256']}")
    print(f"Версия схемы: {project_file.schema_version}")
    print(f"Версия программы: {project_file.program_version}")
    print(f"Дата создания: {project_file.created_at}")
    print(f"Год запуска: {config.mission.launch_year}")
    print(f"Срок миссии, лет: {config.mission.lifetime_years}")
    print(
        "Уровень цикла СА: "
        f"{_solar_cycle_level_title(config.mission.solar_activity_level)}"
    )
    print(f"Вероятность превышения СКЛ: {config.mission.sep_exceedance_probability}")
    print(f"Перигей, км: {config.orbit.perigee_altitude_km}")
    print(f"Апогей, км: {config.orbit.apogee_altitude_km}")
    print(f"Наклонение, град: {config.orbit.inclination_deg}")
    print(f"Аргумент перигея, град: {config.orbit.argument_of_perigee_deg}")
    _print_spectral_settings(
        config, monthly=result is None or pins.get("gcr_access_policy") == MONTHLY_ACCESS_POLICY,
    )
    if config.ost_erb_longitude_deg is not None:
        print(f"ЕРПЗ ОСТ Е.1: 10 витков, начальная долгота узла "
              f"{config.ost_erb_longitude_deg}°, отрезков на виток: "
              f"{config.ost_erb_steps_per_orbit or 'по формуле Е.1'}")
    print(f"Геометрия защиты: {config.shielding.geometry.value}")
    thicknesses = ", ".join(
        str(thickness) for thickness in config.shielding.thicknesses_g_cm2
    )
    print(f"Толщины защиты, г/см²: {thicknesses}")
    print(f"Методика: {config.methodology.profile.value}")
    print(f"ЕРПЗ: {erb_model_title(config.source_model_selection.erb_model_family)}")
    if config.methodology.profile in ERB_PROJECT_PROFILES.values():
        print("Инженерная оценка без нормативного допуска.")
    if config.methodology.profile is MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN:
        if config.assessment_mode is AssessmentMode.PEAK:
            print("Пик ЕРПЗ: огибающая AP8MIN и AE8MAX, не одновременный спектр.")
    _print_irene_window(config)
    transport = project_file.hze_transport
    if transport is not None:
        print(f"Перенос ТЗЧ: {transport.name}, SHA256: {transport.dataset_sha256}")
        if transport.backend_id == "srim_observed_bounded":
            print("Архивный результат: только просмотр. Для расчёта CATIMA создайте новый проект.")
        elif transport.let_edges is None:
            print("Сетки ТЗЧ не сохранены в схеме 1.0; пересчёт только в отдельный файл.")
    elif result is not None:
        print("Перенос ТЗЧ: прежние встроенные таблицы (без внешнего комплекта)")
    elif config.methodology.profile in DEFAULT_CATIMA_PROFILES:
        print("Перенос ТЗЧ по умолчанию: CATIMA (Al и Si), без нормативного допуска.")
    print(f"Дозовая величина: {config.dose_quantity.value}")
    print(f"Единица дозы: {config.dose_unit.value}")

    if project_file.has_legacy_result:
        print("Архивный расчёт без отпечатка. Для выдачи нужен новый расчёт в отдельном файле.")
        return
    if result is None:
        print("Результат расчёта: отсутствует")
        print("Выходные таблицы: отсутствуют")
        return

    print("Результат расчёта: есть")
    _print_ost_erb_coverage(project_file)
    print(f"Нормативная готовность: {str(result.is_release_ready()).lower()}")
    if result.input_data_info:
        for info in result.input_data_info:
            _print_input_data_info(info)
    else:
        print("Исходные данные расчёта: отсутствуют")

    if result.output_tables:
        print(f"Выходные таблицы: {len(result.output_tables)}. Список: show <проект> --list-tables.")
        if len(result.output_tables) <= 10:
            print(", ".join(t.table_id for t in result.output_tables))
        coverage = next((t for t in result.output_tables if t.table_id == COVERAGE_TABLE_ID), None)
        if coverage is not None:
            from radar.spectral_review import review_spectra

            reviews = review_spectra(project_file)
            checks = Counter(r.check for r in reviews)
            levels = Counter(r.coverage for r in reviews)
            print(f"Проверка спектров: числа, сетка и единицы — {checks['checked']}/{len(reviews)}; "
                  f"ошибок {checks['invalid']}, отсутствуют {checks['missing'] + checks['unavailable']}, "
                  f"неоднозначны {checks['ambiguous']}, не запрошены {checks['not_requested']}.")
            print("Покрытие входов: " + "; ".join(f"{_COVERAGE[k]}: {n}" for k, n in levels.items()))
            print(f"Исходный статус INCOMPLETE: {sum(r.status == 'incomplete' for r in reviews)}.")
            print("Причины по каждой защите: show <проект> --spectral-coverage.")
        if result.component_status("single_event_effects") is not ComponentStatus.COMPLETED:
            print("ОРЭ не рассчитаны. Числовых значений нет.")
    else:
        print("Выходные таблицы: отсутствуют")


def _support_value(value: TableCell, unit: str) -> str:
    """Keep absent estimates distinct from numerical zeros."""

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.8g} {unit}"
    return "н/д"


def _print_proton_dose_support(project_file: ProjectFile) -> None:
    """Show only recorded diagnostics; never recalculate a dose from a saved spectrum."""

    if project_file.calculation_config.assessment_mode is AssessmentMode.PEAK:
        print("Пиковый режим: эта диагностика относится к накопленной дозе, не к мощности дозы.")
        return
    result = project_file.calculation_result
    tables = result.output_tables if result is not None else ()
    support = next((t for t in tables if t.table_id == SUPPORT_TABLE_ID), None)
    if support is None:
        print("В файле нет сохранённой таблицы покрытия протонной дозы. Нужен новый расчёт.")
        return
    keys = tuple(col.key for col in support.columns)
    required = {"source", "thickness_g_cm2", "table", "status", "fluence_above_cm2",
                "uncovered_fluence_percent", "covered_dose_rad"}
    if not required.issubset(keys):
        msg = "В сохранённой таблице покрытия протонной дозы отсутствуют обязательные столбцы."
        raise ValueError(msg)
    if not support.rows:
        print("Сохранённая таблица покрытия протонной дозы пуста; численных оценок нет.")
        return
    print("Накопленная протонная доза в Si: диагностика по источникам и таблицам торможения.")
    print("Процент относится к флюенсу, не к дозе. Неизвестный вклад вне диапазона "
          "в дозу не включён. Строки разных таблиц не суммируются.")
    source_names = {"sep": "СКЛ", "gcr": "ГКЛ", "erb": "ЕРПЗ"}
    for row in support.rows:
        fields = dict(zip(keys, row.cells, strict=True))
        source = str(fields["source"])
        print(f"Al {_support_value(fields['thickness_g_cm2'], 'г/см²')} | "
              f"{source_names.get(source.lower(), source)} | {fields['table']} | {fields['status']}")
        if fields.get("upstream_completeness"):
            print(f"  Статус входного спектра: {fields['upstream_completeness']}")
        if fields.get("reason"):
            print(f"  Причина: {fields['reason']}")
        parts = []
        if fields.get("table_min_mev") is not None and fields.get("table_max_mev") is not None:
            parts.append(f"диапазон: {fields['table_min_mev']}–{fields['table_max_mev']} МэВ")
        if "fluence_below_cm2" in fields:
            parts.append("флюенс ниже диапазона: "
                         + _support_value(fields['fluence_below_cm2'], 'см⁻²'))
        parts.extend((
            f"флюенс выше диапазона: {_support_value(fields['fluence_above_cm2'], 'см⁻²')}",
            f"вне диапазона: {_support_value(fields['uncovered_fluence_percent'], '% флюенса')}",
            f"доза на покрытой части: {_support_value(fields['covered_dose_rad'], 'рад(Si)')}",
        ))
        print("  " + "; ".join(parts))
        if fields.get("common_min_mev") is not None and fields.get("common_max_mev") is not None:
            print(f"  Доза в общем диапазоне {fields['common_min_mev']}–{fields['common_max_mev']} "
                  f"МэВ: {_support_value(fields.get('common_window_dose_rad'), 'рад(Si)')}")


_CHECKS = {
    "checked": "числа и формат проверены", "invalid": "ошибка проверки",
    "missing": "нет таблицы", "unavailable": "нет численных данных",
    "ambiguous": "неоднозначный выход", "not_requested": "диагностика отключена",
}
_COVERAGE = {
    "covered": "в заданной области", "bounded": "ограничено областью модели",
    "partial": "частичное", "unavailable": "нет данных",
    "unknown": "не подтверждено", "not_requested": "не запрошено",
}


def _print_spectral_review(project: ProjectFile, target: Path | None = None) -> None:
    from radar.spectral_review import review_spectra

    rows = review_spectra(project)
    if not rows:
        msg = "В файле нет сохранённого реестра спектров. Для его получения нужен новый расчёт."
        if target is not None:
            raise ValueError(msg)
        print(msg)
        return
    mode = assessment_mode_title(project.calculation_config.assessment_mode)
    if target is not None:
        import csv

        with target.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("Режим", "Al, г/см²", "№", "Спектр", "Назначение", "Проверка выхода",
                             "Покрытие входов", "Уточнение", "Все каналы нулевые", "Статус расчёта",
                             "Нормативный допуск", "Версия", "SHA256 результата"))
            digest = project.result_sha256
            for r in rows:
                writer.writerow((mode, str(r.depth).replace(".", ","), r.item, r.product, r.role,
                                 _CHECKS[r.check], _COVERAGE[r.coverage], r.detail,
                                 "—" if r.zero is None else "да" if r.zero else "нет",
                                 r.status.upper(), "да" if r.release_allowed else "нет",
                                 project.program_version, digest))
        print(f"Проверка спектральных выходов: {target}")
        return
    print(f"Спектральные выходы по ТЗ; режим: {mode}")
    print("Проверка чисел, сетки и единиц не подтверждает сходимость или нормативный допуск.")
    for r in rows:
        label = _CHECKS[r.check]
        if r.zero:
            label += "; все численные каналы нулевые"
        if r.role == "diagnostic_peak_envelope":
            label += "; сумма раздельных пиков, не одновременный максимум"
        elif r.role == "diagnostic_proton_let":
            label += "; диагностика ЛПЭ протонов"
        print(f"Al {r.depth} г/см² | №{r.item} {r.product} | {label} | "
              f"покрытие: {_COVERAGE[r.coverage]} | {r.status.upper()} | {r.table_id or '—'}")
        if r.detail:
            print(f"  {r.detail}")
        if r.reason:
            print(f"  {r.reason}")
    allowed = project.calculation_result is not None and project.calculation_result.is_release_ready()
    print(f"Нормативный выпуск: {'разрешён' if allowed else 'не разрешён'}")


def _run_show_command(args: argparse.Namespace) -> int:
    """Run show command."""

    if args.tsv is not None and not (
        args.proton_table or args.sep_ion_table or args.let_threshold or args.spectral_coverage
    ):
        raise ValueError("--tsv требует --proton-table, --sep-ion-table, --let-threshold или --spectral-coverage.")
    if args.al is not None and args.sep_ion_table not in ("energy", "let"):
        raise ValueError("--al применим только к --sep-ion-table energy или let.")
    project_file = read_project_file(args.input)
    if args.list_tables:
        if project_file.calculation_result is None:
            raise ValueError("Нет актуальных таблиц. Нужен расчёт в новый файл.")
        for output in project_file.calculation_result.output_tables:
            print(f"{output.table_id}\t{output.title}")
        return 0
    if args.spectral_forms is not None:
        from radar.report_io import write_new_json_report
        from radar.spectral_forms import spectral_forms

        write_new_json_report(args.spectral_forms, spectral_forms(project_file))
        print(f"Инженерные формы: {args.spectral_forms}. См. статус каждого столбца. Не нормативный выпуск.")
        return 0
    if args.proton_table or args.sep_ion_table or args.let_threshold:
        from radar.compact_spectra import compact_proton_tsv, let_threshold_tsv
        from radar.sep.ion_columns import sep_ion_tsv

        result = project_file.calculation_result
        if result is None:
            if project_file.has_legacy_result:
                raise ValueError("Архивный расчёт: перед выдачей TSV выполните run с новым --output.")
            raise ValueError("В проекте ещё нет расчёта спектров.")
        config = project_file.calculation_config
        orbit = config.orbit
        mission = config.mission
        settings = (
            f"Перигей / апогей: {orbit.perigee_altitude_km:g} / {orbit.apogee_altitude_km:g} км; "
            f"i = {orbit.inclination_deg:g}°; ω = {orbit.argument_of_perigee_deg:g}°; "
            f"старт: {mission.launch_year}; САС, лет: {mission.lifetime_years}"
        )
        if args.proton_table == "erb":
            settings += f"; {erb_model_title(config.source_model_selection.erb_model_family)}"
            if config.methodology.profile is DEFAULT_ENGINEERING_PROFILE:
                if config.irene_fast:
                    settings += "; IRENE Mean: быстрая выборка витков за САС, допуск 10% не гарантирован"
                elif config.irene_full_mission:
                    settings += "; IRENE Mean: все витки за САС"
                else:
                    settings += "; IRENE Mean: обзор первых 10 витков"
            elif config.methodology.profile is MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN:
                settings += "; AP8MIN" if config.assessment_mode is AssessmentMode.PEAK else "; AP8MIN/MAX"
        else:
            settings += f"; Kp = {config.kp}"
            if args.proton_table == "sep" or args.sep_ion_table or args.let_threshold:
                settings += f"; P превышения = {mission.sep_exceedance_probability:g}"
        if config.assessment_mode is AssessmentMode.PEAK:
            settings += "; поканальная огибающая, не одновременный спектр"
        origin = (f"RADAR {project_file.program_version}; {project_file.algorithm_id}; "
                  f"SHA256: {project_file.result_sha256}; инженерная оценка")
        if args.let_threshold:
            body = let_threshold_tsv(project_file, tuple(args.let_threshold))
            label = "порогов ЛПЭ ТЗЧ"
        elif args.sep_ion_table:
            body = sep_ion_tsv(result.output_tables, mode=config.assessment_mode,
                               view=args.sep_ion_table, depth=args.al)
            label = "ТЗЧ СКЛ"
        else:
            body = compact_proton_tsv(result.output_tables, source=args.proton_table,
                                      mode=config.assessment_mode.value)
            label = "протонов"
        table = origin + "\n" + settings.replace(".", ",") + "\n" + body
        if args.tsv is None:
            print(table, end="")
        else:
            with args.tsv.open("x", encoding="utf-8-sig") as stream:
                stream.write(table)
            print(f"Таблица {label} сохранена: {args.tsv}")
        return 0
    if args.proton_dose_support:
        _print_proton_dose_support(project_file)
        return 0
    if args.spectral_coverage:
        _print_spectral_review(project_file, args.tsv)
        return 0
    _print_project_summary(project_file)
    return 0


def _show_ensemble_stability(report: dict[str, Any]) -> None:
    rows = [report["incident"], *report.get("shielding", {}).get("layers", [])]
    print("Разброс по числу сценариев, максимум по частицам и толщинам. Это не погрешность модели.")
    print("Сначала интеграл, затем спектр L1. Нулевые знаменатели исключены.")
    for label in report["ranks"]:
        results = [
            row[name]["stability"]["percentiles"][label]
            for row in rows
            for name in report["incident"]
        ]
        comparisons = []
        for key in ("half_vs_full", "disjoint_halves"):
            metrics = []
            for metric in ("integral", "spectrum_l1"):
                values = [r[key][metric]["percent"] for r in results]
                valid = [v for v in values if v is not None]
                metrics.append(f"{max(valid):.3g}% ({len(valid)}/{len(values)})" if valid else "н/д")
            comparisons.append(" / ".join(metrics))
        print(f"{label}: N/2 и N: {comparisons[0]}; две половины: {comparisons[1]}.")


def main(argv: Sequence[str] | None = None) -> int:
    """Run RADAR command line interface."""

    parser = _build_argument_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "init":
            return _run_init_command(args)

        if args.command == "verify":
            saved = read_project_file(args.input)
            if saved.calculation_result is None:
                reason = "Архивный результат без проверки" if saved.has_legacy_result else "Нет расчёта"
                raise ValueError(f"{reason}. Выполните run с новым --output.")
            print(f"Целостность проверена. {saved.algorithm_id}, SHA256: {saved.result_sha256}")
            print("Это проверка файла, не подтверждение методики или права выпуска.")
            return 0

        if args.command == "prepare-gl4":
            from radar.shielding.mission_local import LocalMissionGL4

            cfg = read_project_file(args.input).calculation_config
            if not cfg.mission_grid_v3:
                raise ValueError("Подготовка GL4 требует штатной сетки mission_grid_v3.")
            model = LocalMissionGL4.for_config(cfg)
            for d in model.depths:
                reused, computed = model.prepare_depth(d)
                print(f"GL4 Al {d:g} г/см²: готово {reused}, рассчитано {computed}", flush=True)
            return 0

        if args.command == "run":
            return _run_calculation_command(args)

        if args.command == "show":
            return _run_show_command(args)

        if args.command == "irene":
            from radar.erb.irene_mission import scenario_report
            from radar.report_io import write_new_json_report

            if args.output.exists():
                raise ValueError("Укажите новый файл отчёта IRENE.")
            config = read_project_file(args.input).calculation_config
            if args.sample_turns is not None:
                print("Выборка витков: сходимость по сроку и за защитой не гарантирована.")
            if args.scenarios is None:
                if args.check_convergence or args.control_turns is not None:
                    raise ValueError("Для проверки сходимости требуется ансамбль --scenarios N.")
                if args.percentiles is not None:
                    raise ValueError("Для --percentiles требуется ансамбль --scenarios N.")
                report = scenario_report(
                    config, args.scenario, sample_turns=args.sample_turns,
                    include_shielding=not args.incident_only, workers=args.workers,
                )
                description = f"сценарий {args.scenario}, без доверительного уровня"
            else:
                from radar.erb.irene_ensemble import DEFAULT_PERCENTILES, ensemble_report

                report = ensemble_report(
                    config, args.scenarios, percentiles=tuple(args.percentiles or DEFAULT_PERCENTILES),
                    sample_turns=args.sample_turns, include_shielding=not args.incident_only, workers=args.workers,
                    check_convergence=args.check_convergence, control_turns=args.control_turns,
                )
                description = f"{args.scenarios} сценариев: {', '.join(report['ranks'])}"
                if args.control_turns is not None:
                    print(f"Контрольное окно: первые {args.control_turns} витков, не весь САС.")
                if args.check_convergence:
                    _show_ensemble_stability(report)
                for label, rank in report["ranks"].items():
                    if rank["endpoint"]:
                        end = "минимум" if rank["endpoint"] == "minimum" else "максимум"
                        print(f"{label} при N={args.scenarios} — {end} выборки.")
            write_new_json_report(args.output, report)
            print(f"IRENE {report['mode']}, {description}: {args.output}")
            scope = "до защиты" if args.incident_only else "до и за защитой Al"
            print(f"ЕРПЗ {scope}. INCOMPLETE.")
            return 0

        parser.error(f"Неподдерживаемая команда: {args.command}")
        return 2
    except FileNotFoundError as exc:
        filename = exc.filename or "неизвестный файл"
        print(f"Ошибка RADAR: файл не найден: {filename}", file=sys.stderr)
        return 1
    except BrokenExecutor as exc:
        print(f"Ошибка RADAR: прерван параллельный расчёт: {exc}. Повторите с --workers 1.", file=sys.stderr)
        return 1
    except (ValueError, BadZipFile, OSError, IreneError, IrbemError) as exc:
        print(f"Ошибка RADAR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # Redirected Windows output may be cp1251, which cannot encode even г/см².
    # Do not alter host application streams when main() is used as a library.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, TextIOWrapper):
            try:
                "г/см²".encode(stream.encoding)
            except UnicodeEncodeError:
                stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
