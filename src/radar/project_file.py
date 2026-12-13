"""RADAR project file format."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import cast

from radar.calculation_protocol import calculation_protocol_snapshot
from radar.calculation_result_snapshot import (
    calculation_result_from_snapshot,
    calculation_result_snapshot,
)
from radar.core.project import CalculationConfig
from radar.core.project_snapshot import (
    calculation_config_from_snapshot,
    calculation_config_snapshot,
    load_project_json,
)
from radar.core.result import CalculationResult
from radar.project_metadata import PROJECT_PROGRAM_NAME, PROJECT_SCHEMA_VERSION
from radar.project_transport import ProjectHzeSelection, recorded_hze
from radar.version import __version__


@dataclass(frozen=True)
class ProjectFile:
    """RADAR project file representation."""

    schema_version: str
    program_name: str
    program_version: str
    created_at: str
    calculation_config: CalculationConfig
    calculation_protocol: tuple[dict[str, str], ...]
    calculation_result: CalculationResult | None = None
    hze_transport: ProjectHzeSelection | None = None

    def __post_init__(self) -> None:
        identity = recorded_hze(self.calculation_result)
        saved = self.hze_transport
        if self.schema_version == "1.0":
            if identity != saved or (saved is not None and saved.let_edges is not None):
                raise ValueError("Несовместимые данные переноса ТЗЧ в старом проекте.")
        elif identity is not None and (
            saved is None or saved.backend_id != identity.backend_id
            or saved.dataset_sha256 != identity.dataset_sha256
            or (identity.let_edges is not None and saved != identity)
        ):
            raise ValueError(
                "Модель ТЗЧ, SHA256 и сетки в hze_transport должны совпадать с результатом расчёта."
            )
        elif saved is not None and saved.let_edges is None:
            raise ValueError("Для сохранения проекта укажите сетки переноса ТЗЧ.")

    @classmethod
    def create(
        cls,
        calculation_config: CalculationConfig,
        *,
        calculation_result: CalculationResult | None = None,
        created_at: datetime | None = None,
        hze_transport: ProjectHzeSelection | None = None,
    ) -> ProjectFile:
        """Create project file representation for a calculation configuration."""

        if calculation_result is not None and calculation_result.config != calculation_config:
            msg = "Project file calculation result does not match calculation configuration."
            raise ValueError(msg)

        timestamp = created_at or datetime.now(UTC)
        if hze_transport is None:
            recorded = recorded_hze(calculation_result)
            if recorded is not None and recorded.let_edges is not None:
                hze_transport = recorded

        return cls(
            schema_version=PROJECT_SCHEMA_VERSION,
            program_name=PROJECT_PROGRAM_NAME,
            program_version=__version__,
            created_at=timestamp.isoformat(),
            calculation_config=calculation_config,
            calculation_protocol=calculation_protocol_snapshot(calculation_config),
            calculation_result=calculation_result,
            hze_transport=hze_transport,
        )

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible project file representation."""

        result_snapshot: dict[str, object] | None = None
        if self.calculation_result is not None:
            result_snapshot = calculation_result_snapshot(self.calculation_result)

        data: dict[str, object] = {
            "schema_version": self.schema_version,
            "program_name": self.program_name,
            "program_version": self.program_version,
            "created_at": self.created_at,
            "calculation_config": calculation_config_snapshot(
                self.calculation_config,
            ),
            "calculation_protocol": [
                dict(entry) for entry in self.calculation_protocol
            ],
            "calculation_result": result_snapshot,
        }
        if self.schema_version != "1.0":
            data["hze_transport"] = self.hze_transport.snapshot() if self.hze_transport else None
        return data

    def to_json(self) -> str:
        """Return stable JSON project file representation."""

        return json.dumps(
            self.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )


def _required_value(data: Mapping[str, object], key: str) -> object:
    """Return required project field value."""

    try:
        return data[key]
    except KeyError as exc:
        msg = f"Required project file field is missing: {key}"
        raise ValueError(msg) from exc


def _required_str(data: Mapping[str, object], key: str) -> str:
    """Return required string project field value."""

    value = _required_value(data, key)
    if not isinstance(value, str):
        msg = f"Project file field must be a string: {key}"
        raise ValueError(msg)
    return value


def _required_mapping(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    """Return required object project field value."""

    value = _required_value(data, key)
    if not isinstance(value, Mapping):
        msg = f"Project file field must be an object: {key}"
        raise ValueError(msg)
    return cast("Mapping[str, object]", value)


def _optional_mapping(
    data: Mapping[str, object],
    key: str,
) -> Mapping[str, object] | None:
    """Return optional object project field value."""

    value = _required_value(data, key)
    if value is None:
        return None

    if not isinstance(value, Mapping):
        msg = f"Project file field must be an object or null: {key}"
        raise ValueError(msg)

    return cast("Mapping[str, object]", value)


def _protocol_entry_from_value(value: object, index: int) -> dict[str, str]:
    """Return project protocol entry from saved value."""

    if not isinstance(value, Mapping):
        msg = f"Project file protocol entry must be an object: {index}"
        raise ValueError(msg)

    entry = cast("Mapping[str, object]", value)
    section = _required_str(entry, "section")
    parameter = _required_str(entry, "parameter")
    protocol_value = _required_str(entry, "value")

    return {
        "section": section,
        "parameter": parameter,
        "value": protocol_value,
    }


def _required_protocol(
    data: Mapping[str, object],
    key: str,
) -> tuple[dict[str, str], ...]:
    """Return required project protocol field value."""

    value = _required_value(data, key)
    if not isinstance(value, (list, tuple)):
        msg = f"Project file field must be an array: {key}"
        raise ValueError(msg)

    return tuple(
        _protocol_entry_from_value(entry, index)
        for index, entry in enumerate(value)
    )


def project_file_from_dict(data: Mapping[str, object]) -> ProjectFile:
    """Restore project file representation from saved dictionary."""

    schema_version = _required_str(data, "schema_version")
    if schema_version not in ("1.0", PROJECT_SCHEMA_VERSION):
        msg = (
            f"Unsupported project schema version: {schema_version}. "
            f"Expected: {PROJECT_SCHEMA_VERSION}."
        )
        raise ValueError(msg)

    program_name = _required_str(data, "program_name")
    if program_name != PROJECT_PROGRAM_NAME:
        msg = (
            f"Unsupported project program name: {program_name}. "
            f"Expected: {PROJECT_PROGRAM_NAME}."
        )
        raise ValueError(msg)

    calculation_config = calculation_config_from_snapshot(
        _required_mapping(data, "calculation_config"),
    )
    calculation_protocol = _required_protocol(data, "calculation_protocol")
    expected_protocol = calculation_protocol_snapshot(
        calculation_config, schema_version=schema_version,
    )

    if calculation_protocol != expected_protocol:
        msg = (
            "Project file calculation protocol does not match "
            "calculation configuration."
        )
        raise ValueError(msg)

    result_data = _optional_mapping(data, "calculation_result")
    calculation_result = (
        calculation_result_from_snapshot(result_data)
        if result_data is not None
        else None
    )

    if calculation_result is not None and calculation_result.config != calculation_config:
        msg = "Project file calculation result does not match calculation configuration."
        raise ValueError(msg)

    if schema_version == "1.0":
        if "hze_transport" in data:
            raise ValueError("Поле hze_transport несовместимо со схемой 1.0.")
        selection = recorded_hze(calculation_result)
    else:
        raw = _required_value(data, "hze_transport")
        selection = None if raw is None else ProjectHzeSelection.restore(raw)

    return ProjectFile(
        schema_version=schema_version,
        program_name=program_name,
        program_version=_required_str(data, "program_version"),
        created_at=_required_str(data, "created_at"),
        calculation_config=calculation_config,
        calculation_protocol=calculation_protocol,
        calculation_result=calculation_result,
        hze_transport=selection,
    )


def project_file_from_json(data: str) -> ProjectFile:
    """Restore project file representation from JSON string."""

    loaded = load_project_json(data)
    if not isinstance(loaded, Mapping):
        msg = "Project file JSON root must be an object."
        raise ValueError(msg)

    return project_file_from_dict(cast("Mapping[str, object]", loaded))
