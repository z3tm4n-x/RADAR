"""Read and write RADAR project files."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import os
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile

from radar.calculation import execute_calculation
from radar.pipelines.execution import MissionRun, resolve_mission
from radar.core.profiles import DEFAULT_CATIMA_PROFILES, SourceModelFamily
from radar.core.project import CalculationConfig, fast_irene_group
from radar.core.result import CalculationResult
from radar.project_file import ProjectFile, project_file_from_json
from radar.project_metadata import CALCULATION_ALGORITHM_ID
from radar.project_transport import ProjectHzeSelection
from radar.erb.irbem import irbem_binary_sha256
from radar.geomagnetic.ost_mission import MONTHLY_ACCESS_POLICY
from radar.shielding.resources import proton_table_identity
from radar.shielding.hze_policy import (
    DEFAULT_CATIMA_SHA256, HzeTransportOptions, load_default_catima, resolve_hze_transport,
)

ProjectPath = str | PathLike[str]


def _write_project(path: Path, contents: str, *, replace_existing: bool) -> None:
    """Keep the original file intact even if serialization or replacement fails."""
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".radar-", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        if replace_existing:
            os.replace(temporary, path)
        elif os.name == "nt":
            # Windows rename is exclusive, including on volumes without hard links.
            os.rename(temporary, path)
        else:
            # Atomic publication without a race between exists() and rename().
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_project_file(
    path: ProjectPath,
    calculation_config: CalculationConfig,
    *,
    calculation_result: CalculationResult | None = None,
    created_at: datetime | None = None,
    hze_transport: HzeTransportOptions | None = None,
    replace_existing: bool = True,
) -> ProjectFile:
    """Save a project. Pass the original options with an externally computed HZE result."""

    selected = resolve_hze_transport(hze_transport=hze_transport)
    project_file = ProjectFile.create(
        calculation_config=calculation_config,
        calculation_result=calculation_result,
        created_at=created_at,
        hze_transport=None if selected is None else ProjectHzeSelection.from_options(selected),
    )
    _write_project(Path(path), project_file.to_json() + "\n", replace_existing=replace_existing)
    return project_file


def calculate_and_save_project_file(
    path: ProjectPath,
    calculation_config: CalculationConfig,
    *,
    created_at: datetime | None = None,
    hze_transport: HzeTransportOptions | None = None,
    mission: MissionRun | None = None,
    replace_existing: bool = True,
) -> ProjectFile:
    """Execute calculation and save a RADAR project file with the result."""

    selected = resolve_hze_transport(hze_transport=hze_transport)
    if not replace_existing and Path(path).exists():
        raise FileExistsError(f"Файл уже существует: {path}. Укажите новый файл.")

    if mission is not None:
        calculation_result = execute_calculation(
            calculation_config, hze_transport=selected, mission=mission,
        )
    elif hze_transport is not None:
        calculation_result = execute_calculation(calculation_config, hze_transport=hze_transport)
    else:
        calculation_result = execute_calculation(calculation_config)

    return save_project_file(
        path=path,
        calculation_config=calculation_config,
        calculation_result=calculation_result,
        created_at=created_at,
        hze_transport=selected,
        replace_existing=replace_existing,
    )


def calculate_project_file(
    input_path: ProjectPath,
    *,
    output_path: ProjectPath | None = None,
    created_at: datetime | None = None,
    hze_transport: HzeTransportOptions | None = None,
    mission: MissionRun | None = None,
    irene_fast: bool | None = None,
    let_thresholds: tuple[float, ...] = (),
    replace_existing: bool = True,
) -> ProjectFile:
    """Read a RADAR project file, execute calculation and save the result."""

    selected = resolve_hze_transport(hze_transport=hze_transport)

    source_project_file = read_project_file(input_path)
    saved = source_project_file.hze_transport
    uses_catima = source_project_file.calculation_config.methodology.profile in DEFAULT_CATIMA_PROFILES
    overwrite = output_path is None or Path(input_path).resolve() == Path(output_path).resolve()
    config = source_project_file.calculation_config
    if irene_fast is not None:
        if type(irene_fast) is not bool or not config.mission_grid_v3 or not (
            config.irene_fast or config.irene_full_mission
        ):
            raise ValueError("Переключение доступно для проектов миссии AE9/AP9.")
        if output_path is None or overwrite or Path(output_path).exists():
            raise ValueError("При смене точности IRENE нужен новый отдельный файл --output.")
        if config.irene_fast != irene_fast:
            config = replace(
                config, irene_fast=irene_fast, irene_full_mission=not irene_fast,
                irene_fast_group=fast_irene_group(config.orbit) if irene_fast else 1,
            )
    if saved is not None:
        # Always replay additional cuts with the same authenticated Si dataset.
        # Explicit nonstandard energy grids still require the original options.
        auto = uses_catima and selected is None and saved.backend_id == "catima_bounded"
        if (auto and saved.dataset_sha256 == DEFAULT_CATIMA_SHA256
                and saved.output_energy_edges is None and saved.let_edges is not None
                and saved != ProjectHzeSelection.legacy_catima_grid()):
            default = load_default_catima()
            if set(default.let_edges).issubset(saved.let_edges):
                selected = replace(default, let_edges=saved.let_edges)
        if not (auto and saved == ProjectHzeSelection.legacy_catima_grid()):
            saved.check_replay(selected)
        if saved.let_edges is None and overwrite:
            raise ValueError(
                "Схема 1.0 не сохраняла сетки ТЗЧ. Для пересчёта укажите отдельный --output."
            )
    elif uses_catima and source_project_file.calculation_result is not None and overwrite:
        raise ValueError(
            "Результат получен со старыми таблицами ТЗЧ. Для перехода на CATIMA "
            "укажите отдельный файл --output."
        )
    result = source_project_file.calculation_result
    if source_project_file.has_legacy_result or source_project_file.algorithm_id not in (
        None, CALCULATION_ALGORITHM_ID,
    ):
        if overwrite or (output_path is not None and Path(output_path).exists()):
            raise ValueError("Для архивного результата требуется новый отдельный файл --output.")
        replace_existing = False
    if overwrite and result is not None:
        family = source_project_file.calculation_config.source_model_selection.erb_model_family
        if family is SourceModelFamily.AE8_AP8_MCILWAIN:
            binaries = [v for e in result.log.entries for k, v in e.details
                        if k == "radbelt_irbem_sha256"]
            if len(binaries) != 1 or binaries[0] != irbem_binary_sha256():
                raise ValueError(
                    "Версия библиотеки IRBEM не записана или изменилась. "
                    "Для пересчёта укажите отдельный файл --output."
                )
        if (any(e.stage == "gcr_geomagnetic_penetration" for e in result.log.entries)
                and not any(("gcr_access_policy", MONTHLY_ACCESS_POLICY) in e.details
                            for e in result.log.entries)):
            raise ValueError(
                "Изменена временная модель проникновения ГКЛ. "
                "Для пересчёта укажите отдельный файл --output."
            )
        mission = resolve_mission(source_project_file.calculation_config, mission)
        mission_pins = [
            (k, v) for e in result.log.entries for k, v in e.details
            if k in {"mission_gl4_sha256", "mission_grid", "irene_blocks_sha256"}
        ]
        if sorted(mission_pins) != sorted(mission.details().items() if mission else ()):
            raise ValueError(
                "Изменён способ расчёта миссии GL4 или комплект блоков IRENE. "
                "Для пересчёта укажите отдельный файл --output."
            )
        pins = [v for e in result.log.entries for k, v in e.details if k == "proton_stopping"]
        if pins != [proton_table_identity()]:
            raise ValueError(
                "Сохранённый расчёт не подтверждает текущие таблицы протонов CATIMA. "
                "Для пересчёта укажите отдельный файл --output."
            )
    if let_thresholds:
        if selected is None and not uses_catima:
            raise ValueError("Для порогов ЛПЭ ТЗЧ требуется расчёт CATIMA.")
        initial = selected or load_default_catima()
        selected = initial.with_let_thresholds(let_thresholds)
        if result is not None and selected != initial and (
            overwrite or (output_path is not None and Path(output_path).exists())
        ):
            raise ValueError("Для добавления порогов ЛПЭ нужен новый отдельный файл --output.")
    timestamp = created_at

    if timestamp is None:
        timestamp = datetime.fromisoformat(source_project_file.created_at)

    return calculate_and_save_project_file(
        path=output_path or input_path,
        calculation_config=config,
        created_at=timestamp,
        hze_transport=selected,
        mission=mission,
        replace_existing=replace_existing,
    )


def read_project_file(path: ProjectPath) -> ProjectFile:
    """Read RADAR project file."""

    return project_file_from_json(Path(path).read_text(encoding="utf-8"))


def load_project_config(path: ProjectPath) -> CalculationConfig:
    """Read calculation configuration from a RADAR project file."""

    return read_project_file(path).calculation_config
