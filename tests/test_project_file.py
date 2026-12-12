import json
from datetime import UTC, datetime

import pytest

from radar import __version__
from radar.core.profiles import MethodologyProfile, SourceModelFamily
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.project_snapshot import (
    calculation_config_from_snapshot_json,
    calculation_config_snapshot_json,
)
from radar.core.result import CalculationResult, ComponentStatus, ModelInfo
from radar.core.units import Unit
from radar.output_tables import OutputTableColumn, OutputTableKind, output_table_from_rows
from radar.project_file import (
    PROJECT_PROGRAM_NAME,
    PROJECT_SCHEMA_VERSION,
    ProjectFile,
    project_file_from_dict,
    project_file_from_json,
)


def _calculation_config() -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(launch_year=2028, lifetime_years=7),
        orbit=OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0),
        methodology=MethodologyConfig(profile=MethodologyProfile.OST_WITH_GOST_SEP),
        kp=4,
    )


def _output_table():
    return output_table_from_rows(
        table_id="dose",
        title="Накопленная доза",
        kind=OutputTableKind.DOSE,
        columns=(
            OutputTableColumn(
                key="thickness",
                title="Толщина защиты",
                unit=Unit.THICKNESS.value,
            ),
            OutputTableColumn(
                key="dose",
                title="Накопленная доза",
                unit=Unit.RAD.value,
            ),
        ),
        rows=(
            {
                "thickness": 1.0,
                "dose": 10.0,
            },
        ),
    )


def _calculation_result() -> CalculationResult:
    result = CalculationResult(config=_calculation_config())
    result = result.set_component_status("СКЛ", ComponentStatus.COMPLETED)
    return result.set_model_info(
        ModelInfo(
            name="СКЛ",
            version="1.0",
            status="расчёт выполнен",
            source="ГОСТ СКЛ",
        ),
    ).set_output_table(_output_table())


def test_project_file_create() -> None:
    created_at = datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC)
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=created_at,
    )

    assert project_file.schema_version == PROJECT_SCHEMA_VERSION
    assert project_file.program_name == PROJECT_PROGRAM_NAME
    assert project_file.program_version == __version__
    assert project_file.created_at == "2028-01-02T03:04:05+00:00"


def test_project_file_to_dict_contains_project_metadata_and_calculation_config() -> None:
    created_at = datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC)
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=created_at,
    )

    data = project_file.to_dict()

    assert data["schema_version"] == PROJECT_SCHEMA_VERSION
    assert data["program_name"] == PROJECT_PROGRAM_NAME
    assert data["program_version"] == __version__
    assert data["created_at"] == "2028-01-02T03:04:05+00:00"

    calculation = data["calculation_config"]
    assert isinstance(calculation, dict)
    source_selection = calculation["source_model_selection"]
    assert isinstance(source_selection, dict)
    assert source_selection["sep_model_family"] == SourceModelFamily.GOST_SEP.value
    assert source_selection["gcr_model_family"] == SourceModelFamily.OST_134_1044_2007.value


def test_project_file_to_dict_contains_calculation_protocol() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    data = project_file.to_dict()
    protocol = data["calculation_protocol"]

    assert isinstance(protocol, list)
    assert {
        "section": "Программа",
        "parameter": "Название программы",
        "value": PROJECT_PROGRAM_NAME,
    } in protocol
    assert {
        "section": "Модели источников излучения",
        "parameter": "СКЛ",
        "value": "ГОСТ СКЛ",
    } in protocol


def test_project_file_from_dict_rejects_protocol_mismatch() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )
    data = project_file.to_dict()
    protocol = data["calculation_protocol"]
    assert isinstance(protocol, list)
    first_entry = protocol[0]
    assert isinstance(first_entry, dict)
    first_entry["value"] = "BROKEN"

    with pytest.raises(
        ValueError,
        match="calculation protocol does not match calculation configuration",
    ):
        project_file_from_dict(data)


def test_project_file_json_round_trip() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    restored = project_file_from_json(project_file.to_json())

    assert restored == project_file


def test_project_file_dict_round_trip() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    restored = project_file_from_dict(project_file.to_dict())

    assert restored == project_file


def test_project_file_to_json_is_json_compatible() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    decoded = json.loads(project_file.to_json())

    assert decoded == project_file.to_dict()


def test_project_file_from_dict_rejects_missing_required_field() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )
    data = project_file.to_dict()
    del data["schema_version"]

    with pytest.raises(ValueError, match="Required project file field is missing"):
        project_file_from_dict(data)


def test_project_file_from_dict_rejects_unsupported_schema_version() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )
    data = project_file.to_dict()
    data["schema_version"] = "999.0"

    with pytest.raises(ValueError, match="Unsupported project schema version"):
        project_file_from_dict(data)


def test_project_file_from_dict_rejects_unsupported_program_name() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )
    data = project_file.to_dict()
    data["program_name"] = "OTHER"

    with pytest.raises(ValueError, match="Unsupported project program name"):
        project_file_from_dict(data)



def test_project_file_to_dict_contains_empty_calculation_result_slot() -> None:
    project_file = ProjectFile.create(
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    assert project_file.to_dict()["calculation_result"] is None


def test_project_file_round_trip_with_calculation_result() -> None:
    result = _calculation_result()
    project_file = ProjectFile.create(
        _calculation_config(),
        calculation_result=result,
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    restored = project_file_from_json(project_file.to_json())

    assert restored == project_file
    assert restored.calculation_result == result


def test_project_file_create_rejects_result_config_mismatch() -> None:
    wrong_result = CalculationResult(
        config=CalculationConfig(
            mission=MissionConfig(launch_year=2030, lifetime_years=7),
            orbit=OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0),
            methodology=MethodologyConfig(profile=MethodologyProfile.OST_WITH_GOST_SEP),
            kp=4,
        ),
    )

    with pytest.raises(
        ValueError,
        match="calculation result does not match calculation configuration",
    ):
        ProjectFile.create(
            _calculation_config(),
            calculation_result=wrong_result,
            created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
        )


def test_project_file_from_json_rejects_non_object_root() -> None:
    with pytest.raises(ValueError, match="Project file JSON root must be an object"):
        project_file_from_json("[]")


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_project_json_rejects_nonfinite_tokens_even_in_unknown_fields(token: str) -> None:
    config = _calculation_config()
    extra = '{"extra": ' + token + ','
    with pytest.raises(ValueError, match="finite"):
        project_file_from_json(extra + ProjectFile.create(config).to_json()[1:])
    with pytest.raises(ValueError, match="finite"):
        calculation_config_from_snapshot_json(extra + calculation_config_snapshot_json(config)[1:])


@pytest.mark.parametrize("number", [float("nan"), float("inf"), -float("inf")])
def test_project_writers_refuse_nonfinite_values(number: float) -> None:
    config = _calculation_config()
    project = ProjectFile.create(config)
    # Simulate a bad internal object bypassing the constructor guard.
    object.__setattr__(config.orbit, "apogee_altitude_km", number)
    with pytest.raises(ValueError):
        project.to_json()
    with pytest.raises(ValueError):
        calculation_config_snapshot_json(config)


@pytest.mark.parametrize("number", [float("nan"), float("inf"), 10**400, True])
def test_project_dict_rejects_bad_number_in_saved_result(number: float) -> None:
    result = _calculation_result()
    data = ProjectFile.create(result.config, calculation_result=result).to_dict()
    saved = data["calculation_result"]
    assert isinstance(saved, dict)
    saved["calculation_config"]["shielding"]["thicknesses_g_cm2"] = [number]
    with pytest.raises(ValueError, match="finite|number"):
        project_file_from_dict(data)
