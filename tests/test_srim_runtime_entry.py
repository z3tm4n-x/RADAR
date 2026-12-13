"""Public SRIM selection is explicit, authenticated, run-local and non-release.

These are dispatch/persistence tests, not stopping-power validation. Synthetic
empty inventories deliberately exercise no native program or physical data.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

import radar.__main__ as cli
import radar.calculation as calculation
import radar.pipelines.execution as execution
import radar.project_io as project_io
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig, ShieldingConfig
from radar.core.result import (
    NORMATIVE_RELEASE_COMPONENT,
    CalculationResult,
    ComponentStatus,
    InputDataInfo,
)
from radar.shielding.hze_policy import SrimHzeTransportOptions
from radar.shielding.srim_dataset import SrimHzeDataset
from test_srim_hze_dataset import bundle

SHA = "a" * 64


def _config() -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(launch_year=2026, lifetime_years=5),
        orbit=OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0),
        shielding=ShieldingConfig(thicknesses_g_cm2=(0.01, 0.1)),
    )


def _options() -> SrimHzeTransportOptions:
    return SrimHzeTransportOptions(
        dataset=SrimHzeDataset(
            sha256=SHA,
            tables_by_z=MappingProxyType({}),
            manifest=MappingProxyType({"status": "INCOMPLETE"}),
        ),
        let_edges=(0.0, 1.0, 2.0),
    )


def _result(config: CalculationConfig, *, name: str = "synthetic_srim") -> CalculationResult:
    return (
        CalculationResult(config=config)
        .set_input_data_info(InputDataInfo(
            name=name,
            source="synthetic dispatch witness",
            table_id=name,
            values=(("dataset_sha256", SHA), ("normative_export_allowed", "false")),
        ))
        .set_component_status(NORMATIVE_RELEASE_COMPONENT, ComponentStatus.INCOMPLETE)
    )


@pytest.mark.parametrize("opt_in", [False, True])
def test_execute_propagates_one_option_to_both_pipelines_without_changing_erb(
    monkeypatch: pytest.MonkeyPatch, opt_in: bool, synthetic_default_catima: None,
) -> None:
    config = _config()
    options = _options() if opt_in else None
    observed: dict[str, dict[str, Any]] = {}
    models = SimpleNamespace(sep_model=object(), gcr_model=object())
    monkeypatch.setattr(execution, "build_pipeline_source_models", lambda *a, **k: models)

    def stub_pipeline(source: str, **kwargs: Any) -> SimpleNamespace:
        observed[source] = kwargs

        def refuse_release() -> None:
            raise ValueError("synthetic diagnostic SRIM selection is INCOMPLETE")

        result = _result(kwargs["config"], name=f"{source}_srim").set_component_status(
            f"{source}_pipeline", ComponentStatus.INCOMPLETE,
        )
        return SimpleNamespace(
            calculation_result=result, source_products=(), on_orbit_products=(),
            shielding_let_by_thickness=(), shielded_products=(), let_products=(),
            production_release_products=refuse_release,
        )

    monkeypatch.setattr(execution, "calculate_sep_pipeline", lambda **kw: stub_pipeline("sep", **kw))
    monkeypatch.setattr(execution, "calculate_gcr_pipeline", lambda **kw: stub_pipeline("gcr", **kw))

    def erb_unchanged(result: CalculationResult, received_config: CalculationConfig) -> tuple[Any, Any]:
        assert received_config is config
        observed["erb"] = {}
        return result, None

    monkeypatch.setattr(calculation, "_set_erb_pipeline_source_state", erb_unchanged)
    monkeypatch.setattr(calculation, "_set_dose_pipeline_state", lambda **kw: kw["result"])
    result = calculation.execute_calculation(config, srim_hze=options)

    assert set(observed) == {"sep", "gcr", "erb"}
    for source in ("sep", "gcr"):
        assert observed[source]["config"] is config
        assert observed[source][f"{source}_model"] is getattr(models, f"{source}_model")
        if opt_in:
            assert observed[source]["srim_hze"] is options
        else:
            assert "srim_hze" not in observed[source]
            assert observed[source]["hze_transport"].backend_id == "catima_bounded"
    if not opt_in:
        assert observed["sep"]["hze_transport"] is observed["gcr"]["hze_transport"]
    assert {info.name for info in result.input_data_info} >= {"sep_srim", "gcr_srim"}
    assert result.component_status(NORMATIVE_RELEASE_COMPONENT) is ComponentStatus.INCOMPLETE
    assert result.component_status(calculation.SINGLE_EVENT_EFFECTS_COMPONENT) is ComponentStatus.INCOMPLETE
    assert not result.is_release_ready()
    assert result.config is config


@pytest.mark.parametrize("entry", ["execute", "sep", "gcr", "project", "save"])
def test_invalid_runtime_options_fail_before_calculation_or_file_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    config = _config()
    path = tmp_path / "existing.radar.json"
    path.write_bytes(b"preserve this file")
    sentinel = Mock(side_effect=AssertionError("no calculation or read should occur"))
    monkeypatch.setattr(calculation, "_set_solar_activity_state", sentinel)
    monkeypatch.setattr(execution, "build_pipeline_source_models", sentinel)
    monkeypatch.setattr(project_io, "read_project_file", sentinel)
    monkeypatch.setattr(project_io, "execute_calculation", sentinel)
    invalid: Any = {"dataset": "not an authenticated options object"}
    with pytest.raises(ValueError, match="SrimHzeTransportOptions"):
        if entry == "execute":
            calculation.execute_calculation(config, srim_hze=invalid)
        elif entry == "sep":
            execution.calculate_sep_pipeline_for_config(config, srim_hze=invalid)
        elif entry == "gcr":
            execution.calculate_gcr_pipeline_for_config(config, srim_hze=invalid)
        elif entry == "project":
            project_io.calculate_project_file(path, srim_hze=invalid)
        else:
            project_io.calculate_and_save_project_file(path, config, srim_hze=invalid)
    sentinel.assert_not_called()
    assert path.read_bytes() == b"preserve this file"


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
def test_project_round_trip_keeps_configuration_and_sha_but_no_runtime_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opt_in: bool, overwrite: bool,
) -> None:
    config = _config()
    options = _options() if opt_in else None
    input_path = tmp_path / "input.radar.json"
    output_path = input_path if overwrite else tmp_path / "result.radar.json"
    source = project_io.save_project_file(input_path, config, hze_transport=options)
    source_bytes = input_path.read_bytes()
    calls: list[dict[str, Any]] = []

    def execute(received: CalculationConfig, **kwargs: Any) -> CalculationResult:
        assert received == config
        calls.append(kwargs)
        return _result(received)

    monkeypatch.setattr(project_io, "execute_calculation", execute)
    saved = project_io.calculate_project_file(
        input_path, output_path=output_path, srim_hze=options,
    )
    assert calls == ([{"srim_hze": options}] if opt_in else [{}])
    assert saved.calculation_config == config
    assert saved.created_at == source.created_at
    restored = project_io.read_project_file(output_path)
    assert restored == saved
    assert restored.calculation_result is not None
    assert not restored.calculation_result.is_release_ready()
    serialized = output_path.read_text(encoding="utf-8")
    assert SHA in serialized
    assert "srim_hze_bundle" not in serialized
    assert str(tmp_path) not in serialized
    if not overwrite:
        assert input_path.read_bytes() == source_bytes


def test_cli_authenticates_once_then_dispatches_without_persisting_bundle_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.radar.json"
    output_path = tmp_path / "result.radar.json"
    bundle_path = tmp_path / "machine-local-observed.zip"
    options = _options()
    source = project_io.save_project_file(input_path, _config(), hze_transport=options)
    load = Mock(return_value=options)
    execute = Mock(side_effect=lambda config, **kwargs: _result(config))
    monkeypatch.setattr(SrimHzeTransportOptions, "from_bundle", load)
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    code = cli.main([
        "run", str(input_path), "--output", str(output_path),
        "--srim-hze-bundle", str(bundle_path), "--srim-hze-sha256", SHA,
    ])
    assert code == 0
    load.assert_called_once_with(bundle_path, expected_sha256=SHA)
    execute.assert_called_once_with(source.calculation_config, srim_hze=options)
    result = project_io.read_project_file(output_path)
    assert result.calculation_config == source.calculation_config
    assert result.calculation_result is not None and not result.calculation_result.is_release_ready()
    assert bundle_path.name not in output_path.read_text(encoding="utf-8")


def test_cli_default_does_not_load_or_pass_srim_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "input.radar.json"
    project_io.save_project_file(path, _config())
    load = Mock(side_effect=AssertionError("default must not load SRIM"))
    # Intentionally accepts only the original positional argument.
    execute = Mock(spec=lambda config: _result(config), side_effect=lambda config: _result(config))
    monkeypatch.setattr(SrimHzeTransportOptions, "from_bundle", load)
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    assert cli.main(["run", str(path)]) == 0
    load.assert_not_called()
    assert execute.call_count == 1 and not execute.call_args.kwargs


def test_cli_valid_synthetic_bundle_uses_real_authentication_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.radar.json"
    bundle_path, digest = bundle(tmp_path)
    historical = SrimHzeTransportOptions.from_bundle(bundle_path, expected_sha256=digest)
    project_io.save_project_file(input_path, _config(), hze_transport=historical)
    load = Mock(wraps=SrimHzeTransportOptions.from_bundle)
    received: list[SrimHzeTransportOptions] = []

    def execute(config: CalculationConfig, *, srim_hze: SrimHzeTransportOptions) -> CalculationResult:
        received.append(srim_hze)
        return CalculationResult(config=config).set_input_data_info(InputDataInfo(
            name="synthetic", source="dispatch only", table_id="synthetic",
            values=(("dataset_sha256", srim_hze.dataset.sha256),),
        ))

    monkeypatch.setattr(SrimHzeTransportOptions, "from_bundle", load)
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    assert cli.main([
        "run", str(input_path), "--srim-hze-bundle", str(bundle_path),
        "--srim-hze-sha256", digest,
    ]) == 0
    load.assert_called_once_with(bundle_path, expected_sha256=digest)
    assert len(received) == 1
    assert received[0].dataset.sha256 == digest
    assert tuple(received[0].dataset.tables_by_z) == (2,)
    assert not received[0].normative_export_allowed
    assert digest in input_path.read_text(encoding="utf-8")
    assert bundle_path.name not in input_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("arguments", [
    ["--srim-hze-bundle", "unused.zip"],
    ["--srim-hze-sha256", SHA],
])
def test_cli_requires_both_flags_before_reading_or_overwriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    path = tmp_path / "preserved.radar.json"
    path.write_bytes(b"not a project, must not even be read")
    calculate = Mock(side_effect=AssertionError("calculation must not run"))
    load = Mock(side_effect=AssertionError("bundle must not be loaded"))
    monkeypatch.setattr(cli, "calculate_project_file", calculate)
    monkeypatch.setattr(SrimHzeTransportOptions, "from_bundle", load)
    assert cli.main(["run", str(path), *arguments]) == 1
    assert "--srim-hze-bundle" in capsys.readouterr().err
    calculate.assert_not_called()
    load.assert_not_called()
    assert path.read_bytes() == b"not a project, must not even be read"


@pytest.mark.parametrize("digest", [SHA, "not-a-sha256", "A" * 64, ""])
def test_cli_bad_bundle_hash_fails_without_calculation_or_output_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    digest: str,
) -> None:
    input_path = tmp_path / "preserved.radar.json"
    input_path.write_bytes(b"input must remain unchanged")
    output_path = tmp_path / "result.radar.json"
    output_path.write_bytes(b"output must remain unchanged")
    bundle_path = tmp_path / "bad.zip"
    bundle_path.write_bytes(b"not the pinned bundle")
    calculate = Mock(side_effect=AssertionError("calculation must not run"))
    monkeypatch.setattr(cli, "calculate_project_file", calculate)
    code = cli.main([
        "run", str(input_path), "--output", str(output_path),
        "--srim-hze-bundle", str(bundle_path), "--srim-hze-sha256", digest,
    ])
    assert code == 1 and "SHA256" in capsys.readouterr().err
    calculate.assert_not_called()
    assert input_path.read_bytes() == b"input must remain unchanged"
    assert output_path.read_bytes() == b"output must remain unchanged"


def test_cli_missing_bundle_fails_before_project_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calculate = Mock(side_effect=AssertionError("calculation must not run"))
    monkeypatch.setattr(cli, "calculate_project_file", calculate)
    assert cli.main([
        "run", str(tmp_path / "absent.radar.json"),
        "--srim-hze-bundle", str(tmp_path / "absent.zip"), "--srim-hze-sha256", SHA,
    ]) == 1
    calculate.assert_not_called()
    assert not (tmp_path / "absent.radar.json").exists()


def test_cli_correct_sha_but_invalid_zip_reports_error_without_overwriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "preserved.radar.json"
    path.write_bytes(b"input must remain unchanged")
    bundle_path = tmp_path / "malformed.zip"
    raw = b"authenticated bytes are not a ZIP archive"
    bundle_path.write_bytes(raw)
    calculate = Mock(side_effect=AssertionError("calculation must not run"))
    monkeypatch.setattr(cli, "calculate_project_file", calculate)
    assert cli.main([
        "run", str(path), "--srim-hze-bundle", str(bundle_path),
        "--srim-hze-sha256", hashlib.sha256(raw).hexdigest(),
    ]) == 1
    error = capsys.readouterr().err
    assert "Ошибка RADAR:" in error and "zip" in error
    assert "Traceback" not in error
    calculate.assert_not_called()
    assert path.read_bytes() == b"input must remain unchanged"
