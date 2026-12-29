"""Verify project replay and recovery without needing a machine-local dataset."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from radar import project_io
from radar.__main__ import main
from radar.calculation_protocol import calculation_protocol_snapshot
from radar.core.log import LogLevel
from radar.core.result import CalculationResult, ModelInfo
from radar.project_file import ProjectFile, project_file_from_dict, project_file_from_json
from radar.project_metadata import PROJECT_SCHEMA_VERSION
from radar.shielding.hze_policy import HzeTransportOptions
from radar.version import __version__
from test_catima_runtime_entry import _options as catima
from hze_fixtures import SHA, _config


def _result(options: HzeTransportOptions) -> CalculationResult:
    return CalculationResult(_config()).add_log_entry(
        LogLevel.INFO, "sep", "HZE",
        {"hze_backend": options.backend_id, "dataset_sha256": options.dataset.sha256},
    )


@pytest.mark.parametrize("old_digest", [None, "1" * 64, "2" * 64])
def test_ae8_replay_pins_binary_without_loading_it_on_show(tmp_path, monkeypatch, capsys, old_digest):
    from radar.shielding.resources import proton_table_identity
    from test_ae8_ap8_mcilwain import config

    path = tmp_path / "ae8.json"
    cfg, opts = config(), catima()
    details = {"radbelt_spacepy_version": "0.8.0", "proton_stopping": proton_table_identity()}
    if old_digest:
        details["radbelt_irbem_sha256"] = old_digest
    result = CalculationResult(cfg).add_log_entry(LogLevel.INFO, "erb_model", "fields", details)
    execute = Mock(return_value=result)
    identify = Mock(return_value="2" * 64)
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    monkeypatch.setattr(project_io, "irbem_binary_sha256", identify)
    project_io.save_project_file(path, cfg, calculation_result=result, hze_transport=opts)
    before = path.read_bytes()
    assert main(["show", str(path)]) == 0
    assert f"IRBEM SHA256: {old_digest or 'не записана'}" in capsys.readouterr().out
    identify.assert_not_called()
    if old_digest == identify.return_value:
        project_io.calculate_project_file(path, hze_transport=opts)
    else:
        with pytest.raises(ValueError, match="IRBEM"):
            project_io.calculate_project_file(path, hze_transport=opts)
        execute.assert_not_called()
        project_io.calculate_project_file(path, output_path=tmp_path / "fresh.json", hze_transport=opts)
        assert path.read_bytes() == before
    execute.assert_called_once()


def test_old_gcr_method_requires_a_new_file(tmp_path, monkeypatch, capsys):
    path = tmp_path / "before.json"
    options = catima()
    old = _result(options).add_log_entry(
        LogLevel.INFO, "gcr_geomagnetic_penetration", "previous method",
        {"penetration_version": "appendix_zh_mission_access_v4"},
    )
    run = Mock(return_value=old)
    monkeypatch.setattr(project_io, "execute_calculation", run)
    project_io.calculate_and_save_project_file(path, _config(), hze_transport=options)
    before = path.read_bytes()
    assert main(["show", str(path)]) == 0
    report = capsys.readouterr().out
    assert "без отметки помесячного доступа" in report
    assert "совмещены по модельным месяцам" not in report
    with pytest.raises(ValueError, match="временная модель"):
        project_io.calculate_project_file(path, hze_transport=options)
    assert run.call_count == 1
    project_io.calculate_project_file(path, output_path=tmp_path / "next.json", hze_transport=options)
    assert run.call_count == 2 and path.read_bytes() == before


def test_pinned_replay_requires_same_provider_hash_and_grids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    options = replace(catima(), output_energy_edges=(0.1, 1.0, 10.0))
    path = tmp_path / "source.radar.json"
    out = tmp_path / "out.radar.json"
    out.write_bytes(b"keep")
    execute = Mock(return_value=_result(options))
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    saved = project_io.calculate_and_save_project_file(path, _config(), hze_transport=options)
    before = path.read_bytes()
    assert saved == project_io.read_project_file(path)
    assert saved.hze_transport.output_energy_edges == options.output_energy_edges
    assert main(["show", str(path)]) == 0
    summary = capsys.readouterr().out
    assert options.display_name in summary and SHA in summary
    execute.reset_mock()
    assert main(["run", str(path)]) == 1
    assert f"--{options.display_name.lower()}-hze-sha256 {SHA}" in capsys.readouterr().err
    for wrong in (
        None,
        replace(options, dataset=replace(options.dataset, sha256="b" * 64)),
        replace(options, let_edges=(0., 2., 4.)), replace(options, output_energy_edges=None),
    ):
        with pytest.raises(ValueError, match="ТЗЧ|Проект требует"):
            project_io.calculate_project_file(path, output_path=out, hze_transport=wrong)
    execute.assert_not_called()
    assert path.read_bytes() == before and out.read_bytes() == b"keep"
    project_io.calculate_project_file(path, output_path=out, hze_transport=options)
    execute.assert_called_once_with(_config(), hze_transport=options)
    assert path.read_bytes() == before == out.read_bytes()


@pytest.mark.parametrize("schema", ["1.0", "1.1"])
def test_srim_history_is_read_only_even_with_explicit_catima(
    schema: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config = _config()
    template = ProjectFile.create(
        config, calculation_result=_result(catima()),
        hze_transport=project_io.ProjectHzeSelection.from_options(catima()),
    ).to_dict()
    old = ProjectFile(
        schema, "RADAR", "0.1.0", "2026-01-01T00:00:00+00:00", config,
        calculation_protocol_snapshot(config, schema_version=schema, program_version="0.1.0"),
    ).to_dict()
    old["calculation_result"] = template["calculation_result"]
    if schema == "1.1":
        old["hze_transport"] = template["hze_transport"]
    path = tmp_path / "archived.json"
    target = tmp_path / "keep.json"
    target.write_bytes(b"keep")
    path.write_text(json.dumps(old).replace("catima_bounded", "srim_observed_bounded"),
                    encoding="utf-8")
    before = path.read_bytes()
    assert project_io.read_project_file(path).to_dict() == json.loads(before)
    assert main(["show", str(path)]) == 0
    summary = capsys.readouterr().out
    assert "SRIM" in summary and "только просмотр" in summary
    forbidden = Mock(side_effect=AssertionError("Archive cannot start a calculation"))
    monkeypatch.setattr(project_io, "execute_calculation", forbidden)
    for options in (None, catima()):
        for out in (None, target):
            with pytest.raises(ValueError, match="только для просмотра"):
                project_io.calculate_project_file(path, output_path=out, hze_transport=options)
    forbidden.assert_not_called()
    assert path.read_bytes() == before and target.read_bytes() == b"keep"


def test_legacy_native_result_can_only_be_recomputed_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, options = _config(), catima()
    path = tmp_path / "old.json"
    out = tmp_path / "new.json"
    original = ProjectFile(
        "1.0", "RADAR", __version__, "2026-01-01T00:00:00+00:00", cfg,
        calculation_protocol_snapshot(cfg, schema_version="1.0"),
    ).to_dict()
    original["calculation_result"] = project_io.save_project_file(
        out, cfg, calculation_result=_result(options), hze_transport=options,
    ).to_dict()["calculation_result"]
    path.write_text(json.dumps(original), encoding="utf-8")
    before = path.read_bytes()
    restored = project_io.read_project_file(path)
    assert restored.to_dict() == original
    assert restored.hze_transport.let_edges is None
    execute = Mock(return_value=_result(options))
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    with pytest.raises(ValueError, match="CATIMA"):
        project_io.calculate_project_file(path, output_path=out)
    for target in (None, path, out):
        with pytest.raises(ValueError, match="--output"):
            project_io.calculate_project_file(path, output_path=target, hze_transport=options)
    execute.assert_not_called()
    new = project_io.calculate_project_file(path, output_path=tmp_path / "fresh.json", hze_transport=options)
    assert path.read_bytes() == before
    assert new.schema_version == PROJECT_SCHEMA_VERSION and new.hze_transport.let_edges == options.let_edges


def test_reject_incomplete_or_contradictory_settings(tmp_path: Path) -> None:
    options = catima()
    saved = project_io.save_project_file(
        tmp_path / "source.json", _config(), calculation_result=_result(options),
        hze_transport=options,
    )
    data = saved.to_dict()
    selection = data.pop("hze_transport")
    with pytest.raises(ValueError, match="hze_transport"):
        project_file_from_dict(data)
    for corrupt in (
        None, {}, {**selection, "backend_id": "srim_observed_bounded"},
        {**selection, "dataset_sha256": "b" * 64}, {**selection, "let_edges": None},
        {**selection, "let_edges": [False, 1., 2.]}, {**selection, "path": "local"},
    ):
        with pytest.raises(ValueError):
            project_file_from_dict({**data, "hze_transport": corrupt})
    conflicting = _result(options).add_log_entry(
        LogLevel.INFO, "gcr", "HZE", {"hze_backend": options.backend_id, "dataset_sha256": "b"*64},
    )
    with pytest.raises(ValueError, match="противоречивые"):
        ProjectFile.create(_config(), calculation_result=conflicting)
    with pytest.raises(ValueError, match="Duplicate project JSON"):
        project_file_from_json('{"hze_transport": {}, "hze_transport": null}')
    for result in (CalculationResult(_config()), _result(options)):
        contradictory_model = result.set_model_info(ModelInfo(
            name="gcr_catima_hze", version="v1", status="diagnostic",
            source="CATIMA HZE dataset sha256:" + "b" * 64,
        ))
        with pytest.raises(ValueError, match="не подтверждены"):
            ProjectFile.create(_config(), calculation_result=contradictory_model)


def test_failed_replace_preserves_original_and_removes_only_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "project.json"
    project_io.save_project_file(path, _config())
    before = path.read_bytes()
    monkeypatch.setattr(project_io.os, "replace", Mock(side_effect=PermissionError("busy")))
    with pytest.raises(PermissionError, match="busy"):
        project_io.save_project_file(path, _config(), hze_transport=catima())
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("command", ["init", "show"])
def test_redirected_cp1251_cli_preserves_russian_and_units(tmp_path: Path, command: str) -> None:
    path = tmp_path / "project.json"
    project_io.save_project_file(path, _config())
    result = subprocess.run(
        [sys.executable, "-m", "radar", command, "--help" if command == "init" else str(path)],
        env={**os.environ, "PYTHONIOENCODING": "cp1251"}, capture_output=True, check=True,
    )
    assert "г/см²" in result.stdout.decode("utf-8")
