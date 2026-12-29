"""A saved result records an earlier decision; it cannot grant a new release."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from radar.__main__ import main
from radar.calculation import _set_normative_release_state
from radar.calculation_result_snapshot import (
    calculation_result_from_snapshot,
    calculation_result_snapshot,
)
from radar.core.log import LogLevel
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig
from radar.core.result import NORMATIVE_RELEASE_COMPONENT, CalculationResult, ComponentStatus
from radar.output_tables import OutputTableColumn, OutputTableKind, output_table_from_rows
from radar.project_io import read_project_file, save_project_file
from radar.spectral_coverage import COVERAGE_TABLE_ID, spectral_coverage_table


def _config() -> CalculationConfig:
    return CalculationConfig(MissionConfig(2026, 5), OrbitConfig.circular(400.0, 51.6))


def _legacy_placeholder():
    return output_table_from_rows(
        table_id="single_event_effects", title="Legacy", kind=OutputTableKind.SUMMARY,
        columns=(OutputTableColumn("value", "value"),), rows=({"value": 0.0},),
        metadata={"status": "placeholder"},
    )


def test_forged_release_with_missing_spectra_and_see_is_diagnostic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    result = CalculationResult(_config())
    result = result.set_output_table(spectral_coverage_table(result))
    result = result.set_output_table(_legacy_placeholder())
    result = result.set_component_status(COVERAGE_TABLE_ID, ComponentStatus.INCOMPLETE)
    result = result.set_component_status("single_event_effects", ComponentStatus.SKIPPED)
    result = result.set_component_status(NORMATIVE_RELEASE_COMPONENT, ComponentStatus.COMPLETED)
    path = tmp_path / "forged.radar.json"
    save_project_file(path, result.config, calculation_result=result)
    before = path.read_bytes()
    restored = read_project_file(path).calculation_result
    assert restored == result
    assert not restored.is_release_ready()
    assert main(["show", str(path)]) == 0
    assert "Нормативная готовность: false" in capsys.readouterr().out
    assert main(["show", str(path), "--spectral-coverage"]) == 0
    assert "Нормативный выпуск: не разрешён" in capsys.readouterr().out
    assert path.read_bytes() == before


@pytest.mark.parametrize("value", ["nan", "inf", "1e999"])
def test_invalid_cli_input_leaves_existing_project_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str,
) -> None:
    path = tmp_path / "existing.radar.json"
    save_project_file(path, _config())
    before = path.read_bytes()
    assert main([
        "init", str(path), "--launch-year", "2026", "--lifetime-years", "5",
        "--orbit", "geo", "--shield-thickness", value,
    ]) == 1
    assert "finite" in capsys.readouterr().err
    assert path.read_bytes() == before


def _complete_fixture() -> CalculationResult:
    """Synthetic release inputs for a control-flow test, not a physical validation."""

    result = CalculationResult(_config())
    for component in (
        "sep_pipeline", "gcr_pipeline", "erb_pipeline", "dose_pipeline",
        COVERAGE_TABLE_ID, "single_event_effects",
    ):
        result = result.set_component_status(component, ComponentStatus.COMPLETED)
    for table_id in ("dose_by_thickness", "single_event_effects"):
        result = result.set_output_table(output_table_from_rows(
            table_id=table_id, title=table_id, kind=OutputTableKind.SUMMARY,
            columns=(OutputTableColumn("value", "value"),), rows=({"value": 1.0},),
        ))
    return result.set_output_table(spectral_coverage_table(result))


def _validate(result: CalculationResult, monkeypatch: pytest.MonkeyPatch) -> CalculationResult:
    monkeypatch.setattr("radar.data.audit.audit_normative_resources", Mock(
        return_value=Mock(release_ready=True),
    ))
    monkeypatch.setattr("radar.calculation.coverage_blocks_required_spectra", Mock(
        return_value=False,
    ))
    pipeline = Mock()
    pipeline.production_release_products.return_value = (object(),)
    return _set_normative_release_state(
        result=result, profile=result.config.methodology.profile,
        sep_pipeline_result=pipeline, gcr_pipeline_result=pipeline, erb_pipeline_result=pipeline,
    )


def test_only_unchanged_live_result_can_be_issued(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    live = _validate(_complete_fixture(), monkeypatch)
    assert live.log.entries[-1].stage == NORMATIVE_RELEASE_COMPONENT
    assert live.is_release_ready()
    assert not replace(live, output_tables=()).is_release_ready()
    assert not live.add_log_entry(LogLevel.INFO, "later", "edited").is_release_ready()
    assert not live.set_component_status("dose_pipeline", ComponentStatus.SKIPPED).is_release_ready()

    snapshot = calculation_result_snapshot(live)
    assert "_release_validated" not in snapshot
    snapshot["_release_validated"] = True
    restored = calculation_result_from_snapshot(snapshot)
    assert restored == live and not restored.is_release_ready()
    assert restored.component_status(NORMATIVE_RELEASE_COMPONENT) is ComponentStatus.COMPLETED
    for name in ("saved", "resaved"):
        path = tmp_path / f"{name}.radar.json"
        save_project_file(path, restored.config, calculation_result=restored)
        loaded = read_project_file(path).calculation_result
        assert loaded == live and not loaded.is_release_ready()
        restored = loaded


def test_live_release_gate_rejects_status_and_table_contradictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _complete_fixture()
    for invalid in (
        result.add_log_entry(LogLevel.ERROR, "error", "failed"),
        result.set_component_status("sep_pipeline", ComponentStatus.INCOMPLETE),
        result.set_component_status("dose_pipeline", ComponentStatus.SKIPPED),
        result.set_component_status("single_event_effects", ComponentStatus.NOT_STARTED),
        result.set_component_status(COVERAGE_TABLE_ID, ComponentStatus.INCOMPLETE),
        result.set_output_table(_legacy_placeholder()),
        replace(result, output_tables=()),
    ):
        checked = _validate(invalid, monkeypatch)
        assert not checked.is_release_ready()
        assert checked.component_status(NORMATIVE_RELEASE_COMPONENT) is ComponentStatus.INCOMPLETE


def test_duplicate_component_status_is_ambiguous() -> None:
    snapshot = calculation_result_snapshot(CalculationResult(_config()))
    snapshot["component_statuses"] = [
        {"component": NORMATIVE_RELEASE_COMPONENT, "status": "completed"},
        {"component": NORMATIVE_RELEASE_COMPONENT, "status": "incomplete"},
    ]
    with pytest.raises(ValueError, match="Duplicate calculation component"):
        calculation_result_from_snapshot(snapshot)
