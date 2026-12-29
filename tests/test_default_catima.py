"""Default transport and safe project migration, independent of local data."""
from __future__ import annotations

from dataclasses import replace
import json
from typing import Any
from unittest.mock import Mock

import pytest

from radar import project_io
from radar.__main__ import main
from radar.core.profiles import DEFAULT_CATIMA_PROFILES, DEFAULT_METHODOLOGY_PROFILE
from radar.core.log import LogLevel
from radar.core.result import CalculationResult
from radar.data.audit import DataAuditScope, audit_normative_resources
from radar.project_transport import ProjectHzeSelection
from radar.project_file import project_file_from_dict
from radar.shielding import hze_policy as policy, resources
from radar.shielding.catima_dataset import CatimaHzeDataset
from hze_fixtures import _config


@pytest.mark.parametrize("profile", sorted(DEFAULT_CATIMA_PROFILES))
def test_pinned_offline_selection_and_audit_share_one_bundle(monkeypatch, tmp_path, profile):
    bundle = tmp_path / "catima.json"
    monkeypatch.setenv("RADAR_CATIMA_BUNDLE", str(bundle))
    data = CatimaHzeDataset(policy.DEFAULT_CATIMA_SHA256, {}, {"status": "INCOMPLETE"})
    load = Mock(return_value=data)
    monkeypatch.setattr(policy, "load_catima_hze_dataset", load)
    selected = policy.resolve_hze_transport(profile=profile)
    assert isinstance(selected, policy.CatimaHzeTransportOptions)
    assert ProjectHzeSelection.from_options(selected) == ProjectHzeSelection(
        "catima_bounded", policy.DEFAULT_CATIMA_SHA256, policy.catima_let_edges(data)
    )
    report = audit_normative_resources(
        strict=True, scope=DataAuditScope.for_profile(profile), hze_transport=selected,
    )
    load.assert_called_once_with(bundle, expected_sha256=policy.DEFAULT_CATIMA_SHA256)
    assert json.loads(report.to_json())["external_hze"]["dataset_sha256"] == data.sha256
    assert not report.release_ready
    assert not any(path.startswith("stopping/hze_") for path in report.audited_paths)
    assert "unqualified_hze_transport" in {f.code for f in report.findings}


@pytest.mark.parametrize("kind", ["missing", "corrupt", "relative"])
def test_failed_default_never_falls_back_or_writes(tmp_path, monkeypatch, capsys, kind):
    src, dst = tmp_path / "input.json", tmp_path / "out.json"
    project_io.save_project_file(src, _config())
    before = src.read_bytes()
    dst.write_bytes(b"keep")
    path = tmp_path / "bad.json"
    if kind == "corrupt":
        path.write_bytes(b"{}")
    monkeypatch.setenv("RADAR_CATIMA_BUNDLE", "bad.json" if kind == "relative" else str(path))
    fail = Mock(side_effect=AssertionError("Must not start calculations"))
    monkeypatch.setattr("radar.calculation._set_solar_activity_state", fail)
    assert main(["run", str(src), "--output", str(dst), "--overwrite"]) == 1
    assert "RADAR_CATIMA_BUNDLE" in capsys.readouterr().err
    fail.assert_not_called()
    assert src.read_bytes() == before and dst.read_bytes() == b"keep"
    assert main(["show", str(src)]) == 0  # viewing a project never needs the bundle
    audit = audit_normative_resources(scope=DataAuditScope.for_profile(DEFAULT_METHODOLOGY_PROFILE))
    assert not audit.release_ready and audit.hze_sha256 is None
    assert "missing_or_invalid_catima" in {f.code for f in audit.findings}
    assert str(tmp_path) not in audit.to_json()


def test_legacy_unpinned_result_requires_new_file(tmp_path, monkeypatch):
    cfg = _config()
    src, dst = tmp_path / "old.json", tmp_path / "new.json"
    project_io.save_project_file(src, cfg, calculation_result=CalculationResult(cfg))
    before = src.read_bytes()
    execute = Mock(return_value=CalculationResult(cfg))
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    for output in (None, src):
        with pytest.raises(ValueError, match="--output"):
            project_io.calculate_project_file(src, output_path=output)
    execute.assert_not_called()
    project_io.calculate_project_file(src, output_path=dst)
    execute.assert_called_once()
    assert src.read_bytes() == before and dst.is_file()


def test_srim_cannot_be_selected_for_a_new_project(tmp_path):
    src = tmp_path / "input.json"
    project_io.save_project_file(src, _config())
    before = src.read_bytes()
    with pytest.raises(TypeError, match="srim_hze"):
        project_io.calculate_project_file(src, srim_hze=object())
    assert src.read_bytes() == before


@pytest.mark.parametrize("old_pin", [None, "catima:unmatched"])
def test_legacy_proton_result_is_readable_but_not_overwritten(tmp_path, monkeypatch, old_pin):
    cfg = _config()
    details = {"hze_selection": json.dumps(ProjectHzeSelection.legacy_catima_grid().snapshot())}
    if old_pin:
        details["proton_stopping"] = old_pin
    result = CalculationResult(cfg).add_log_entry(LogLevel.INFO, "start", "settings", details)
    src = tmp_path / "old.json"
    project_io.save_project_file(src, cfg, calculation_result=result)
    before = src.read_bytes()
    monkeypatch.setattr(project_io, "execute_calculation", Mock(side_effect=AssertionError))
    assert project_io.read_project_file(src).calculation_result == result
    with pytest.raises(ValueError, match="протонов CATIMA"):
        project_io.calculate_project_file(src)
    assert src.read_bytes() == before


def test_auto_replay_rejects_changed_grids_and_agrees_with_log(tmp_path, monkeypatch):
    cfg = _config()
    selection = ProjectHzeSelection.legacy_catima_grid()
    result = CalculationResult(cfg).add_log_entry(
        LogLevel.INFO, "start", "settings", {"hze_selection": json.dumps(selection.snapshot())},
    )
    src, dst = tmp_path / "input.json", tmp_path / "repeat.json"
    saved = project_io.save_project_file(src, cfg, calculation_result=result)
    assert saved.hze_transport == selection
    modified = replace(selection, output_energy_edges=(0.1, 1., 10.)).snapshot()
    with pytest.raises(ValueError, match="ТЗЧ"):
        project_file_from_dict({**saved.to_dict(), "hze_transport": modified})
    execute = Mock(return_value=result)
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    project_io.calculate_project_file(src, output_path=dst)
    assert src.read_bytes() == dst.read_bytes()
    execute.reset_mock()
    # A legitimate, but nonstandard configuration must not be replayed as default.
    custom = policy.CatimaHzeTransportOptions(
        CatimaHzeDataset(selection.dataset_sha256, {}, {}),
        output_energy_edges=(0.1, 1., 10.),
    )
    project_io.save_project_file(src, cfg, hze_transport=custom)
    with pytest.raises(ValueError, match="CATIMA"):
        project_io.calculate_project_file(src, output_path=dst)
    execute.assert_not_called()


def test_auto_replay_preserves_and_extends_saved_let_thresholds(tmp_path, monkeypatch):
    data = CatimaHzeDataset(policy.DEFAULT_CATIMA_SHA256, {}, {})
    base = policy.CatimaHzeTransportOptions(data, let_edges=policy.catima_let_edges(data))
    monkeypatch.setattr(project_io, "load_default_catima", lambda: base)
    src, dst = tmp_path / "input.json", tmp_path / "extended.json"
    saved = base.with_let_thresholds((1.53,))
    project_io.save_project_file(src, _config(), hze_transport=saved)
    before = src.read_bytes()
    run = Mock()
    monkeypatch.setattr(project_io, "calculate_and_save_project_file", run)
    project_io.calculate_project_file(src, output_path=dst)
    assert run.call_args.kwargs["hze_transport"] == saved
    project_io.calculate_project_file(src, output_path=dst, let_thresholds=(2.71828, 1.53))
    assert run.call_args.kwargs["hze_transport"] == saved.with_let_thresholds((2.71828,))
    assert src.read_bytes() == before


def test_loader_does_not_read_legacy_hze_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden() -> Any:
        pytest.fail("Legacy HZE loader must not run for CATIMA selection")
    monkeypatch.setattr(resources, "load_normative_hze_al_range_tables", forbidden)
    monkeypatch.setattr(resources, "load_normative_hze_si_let_tables", forbidden)
    tables = resources.load_normative_shielding_tables(include_hze=False)
    assert tables.hze_al_ranges_by_z == {} and tables.hze_si_let_by_z == {}
    assert tables.proton_al_range is not None and tables.proton_si_let is not None


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_loader_rejects_nonboolean_switch(value: Any) -> None:
    with pytest.raises(ValueError, match="boolean"):
        resources.load_normative_shielding_tables(include_hze=value)
