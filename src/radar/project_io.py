"""Read and write RADAR project files."""

from __future__ import annotations

from datetime import datetime
from os import PathLike
from pathlib import Path

from radar.calculation import execute_calculation
from radar.core.project import CalculationConfig
from radar.core.result import CalculationResult
from radar.project_file import ProjectFile, project_file_from_json
from radar.shielding.hze_policy import (
    HzeTransportOptions, SrimHzeTransportOptions, resolve_hze_transport,
)

ProjectPath = str | PathLike[str]


def save_project_file(
    path: ProjectPath,
    calculation_config: CalculationConfig,
    *,
    calculation_result: CalculationResult | None = None,
    created_at: datetime | None = None,
) -> ProjectFile:
    """Save calculation configuration to a RADAR project file."""

    project_file = ProjectFile.create(
        calculation_config=calculation_config,
        calculation_result=calculation_result,
        created_at=created_at,
    )
    Path(path).write_text(project_file.to_json() + "\n", encoding="utf-8")
    return project_file


def calculate_and_save_project_file(
    path: ProjectPath,
    calculation_config: CalculationConfig,
    *,
    created_at: datetime | None = None,
    srim_hze: SrimHzeTransportOptions | None = None,
    hze_transport: HzeTransportOptions | None = None,
) -> ProjectFile:
    """Execute calculation and save a RADAR project file with the result."""

    resolve_hze_transport(srim_hze=srim_hze, hze_transport=hze_transport)

    if hze_transport is not None:
        calculation_result = execute_calculation(calculation_config, hze_transport=hze_transport)
    else:
        calculation_result = (
            execute_calculation(calculation_config)
            if srim_hze is None
            else execute_calculation(calculation_config, srim_hze=srim_hze)
        )

    return save_project_file(
        path=path,
        calculation_config=calculation_config,
        calculation_result=calculation_result,
        created_at=created_at,
    )


def calculate_project_file(
    input_path: ProjectPath,
    *,
    output_path: ProjectPath | None = None,
    created_at: datetime | None = None,
    srim_hze: SrimHzeTransportOptions | None = None,
    hze_transport: HzeTransportOptions | None = None,
) -> ProjectFile:
    """Read a RADAR project file, execute calculation and save the result."""

    resolve_hze_transport(srim_hze=srim_hze, hze_transport=hze_transport)

    source_project_file = read_project_file(input_path)
    timestamp = created_at

    if timestamp is None:
        timestamp = datetime.fromisoformat(source_project_file.created_at)

    if hze_transport is not None:
        return calculate_and_save_project_file(
            path=output_path or input_path,
            calculation_config=source_project_file.calculation_config,
            created_at=timestamp, hze_transport=hze_transport,
        )
    if srim_hze is not None:
        return calculate_and_save_project_file(
            path=output_path or input_path,
            calculation_config=source_project_file.calculation_config,
            created_at=timestamp,
            srim_hze=srim_hze,
        )
    return calculate_and_save_project_file(
        path=output_path or input_path,
        calculation_config=source_project_file.calculation_config,
        created_at=timestamp,
    )


def read_project_file(path: ProjectPath) -> ProjectFile:
    """Read RADAR project file."""

    return project_file_from_json(Path(path).read_text(encoding="utf-8"))


def load_project_config(path: ProjectPath) -> CalculationConfig:
    """Read calculation configuration from a RADAR project file."""

    return read_project_file(path).calculation_config
