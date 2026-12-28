"""Dispatch of the two new-project models and compatibility of historical inputs."""

import pytest

from radar.__main__ import main
from radar.calculation_protocol import calculation_protocol_text, erb_model_title
from radar.core.profiles import DEFAULT_CATIMA_PROFILES, MethodologyProfile, SourceModelFamily
from radar.data.audit import normative_resource_paths_for_profile
from radar.erb import IreneErbModel, IreneMissionErbModel, McIlwainAe8Ap8ErbModel, OstErbModel
from radar.pipelines.execution import build_pipeline_source_models
from radar.project_io import read_project_file

MISSION = ["--launch-year", "2026", "--lifetime-years", "5"]


@pytest.mark.parametrize("mode", ["peak", "cumulative"])
@pytest.mark.parametrize("name,profile,model", [
    ("AE8/AP8", MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN, McIlwainAe8Ap8ErbModel),
    ("AE9/AP9", MethodologyProfile.OST_WITH_IRENE_ERB, IreneMissionErbModel),
])
def test_model_choice_round_trip(tmp_path, capsys, mode, name, profile, model):
    path = tmp_path / "input.json"
    args = [*MISSION, "--assessment-mode", mode]
    assert main(["init", str(path), *args, "--erb-model", name.lower()]) == 0
    assert name in capsys.readouterr().out
    project = read_project_file(path)
    cfg = project.calculation_config
    assert cfg.methodology.profile is profile
    assert profile in DEFAULT_CATIMA_PROFILES
    assert cfg.irene_fast is (name == "AE9/AP9")
    assert not cfg.irene_full_mission
    assert type(build_pipeline_source_models(cfg).erb_model) is model
    selection = cfg.source_model_selection
    assert selection.sep_model_family is SourceModelFamily.OST_134_1044_2007
    assert selection.gcr_model_family is SourceModelFamily.OST_134_1044_2007
    title = erb_model_title(selection.erb_model_family)
    assert name in title
    assert "по ОСТ" not in title
    assert f"ЕРПЗ: {title}" in calculation_protocol_text(cfg)
    assert main(["show", str(path)]) == 0
    output = capsys.readouterr().out
    assert f"ЕРПЗ: {title}" in output
    assert "CATIMA" in output and "без нормативного допуска" in output


@pytest.mark.parametrize("legacy,profile,model", [
    ("ost", MethodologyProfile.OST_134_1044_2007, OstErbModel),
    ("engineering", MethodologyProfile.OST_WITH_IRENE_ERB, IreneErbModel),
])
def test_legacy_commands_keep_their_implementation(tmp_path, legacy, profile, model):
    path = tmp_path / "legacy.json"
    assert main(["init", str(path), *MISSION, "--profile", legacy]) == 0
    cfg = read_project_file(path).calculation_config
    assert cfg.methodology.profile is profile
    assert not cfg.irene_full_mission and not cfg.irene_fast
    assert type(build_pipeline_source_models(cfg).erb_model) is model
    if legacy == "ost":
        assert "AE8/AP8" not in calculation_protocol_text(cfg)


def test_only_two_public_choices_and_default(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["init", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--erb-model {AE8/AP8,AE9/AP9}" in help_text
    assert "--irene-preview" in help_text
    assert "--profile" not in help_text
    path = tmp_path / "default.json"
    assert main(["init", str(path), *MISSION]) == 0
    cfg = read_project_file(path).calculation_config
    assert cfg.methodology.profile is MethodologyProfile.OST_WITH_IRENE_ERB
    assert cfg.irene_fast and not cfg.irene_full_mission


@pytest.mark.parametrize("mode", ["peak", "cumulative"])
@pytest.mark.parametrize("preview", [False, True])
def test_irene_window_from_new_project_survives_reload(tmp_path, capsys, mode, preview):
    p = tmp_path / "mission.json"
    args = ["--irene-preview"] if preview else []
    assert main(["init", str(p), *MISSION, "--assessment-mode", mode, *args]) == 0
    created = capsys.readouterr().out
    cfg = read_project_file(p).calculation_config
    assert cfg.irene_fast is not preview
    assert not cfg.irene_full_mission
    expected = IreneErbModel if preview else IreneMissionErbModel
    assert type(build_pipeline_source_models(cfg).erb_model) is expected
    assert main(["show", str(p)]) == 0
    for text in (created, capsys.readouterr().out):
        assert ("Быстрая оценка IRENE" in text) is not preview
        assert ("первые 10 витков" in text) is preview
        assert ("Обзор IRENE" in text) is preview
        assert ("Пик ЕРПЗ" in text) == (mode == "peak")
        assert ("Флюенс ЕРПЗ" in text) == (mode == "cumulative")


@pytest.mark.parametrize("args", [
    ["--erb-model", "COSRAD"],
    ["--erb-model", "ae8_ap8_mcilwain"],
    ["--erb-model", "AE8/AP8", "--profile", "engineering"],
    ["--profile", "ost", "--erb-model", "AE9/AP9"],
    ["--irene-preview", "--irene-full-mission"],
    ["--irene-full-mission", "--irene-preview"],
    ["--irene-fast", "--irene-full-mission"],
    ["--irene-fast", "--irene-preview"],
])
def test_unknown_or_conflicting_selection_does_not_create_project(tmp_path, args):
    path = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as exc:
        main(["init", str(path), *MISSION, *args])
    assert exc.value.code == 2
    assert not path.exists()


@pytest.mark.parametrize("flag,a,b", [
    ("--erb-model", "AE8/AP8", "AE9/AP9"), ("--profile", "ost", "engineering"),
])
def test_repeated_option_cannot_silently_switch_models(tmp_path, flag, a, b):
    path = tmp_path / "conflict.json"
    assert main(["init", str(path), *MISSION, flag, a, flag, b]) == 1
    assert not path.exists()


def test_missing_irbem_stops_before_transport_and_preserves_input(tmp_path, capsys, monkeypatch):
    import sys

    path = tmp_path / "input.json"
    output = tmp_path / "output.json"
    monkeypatch.setitem(sys.modules, "spacepy", None)
    monkeypatch.setenv("RADAR_CATIMA_BUNDLE", "not-a-path")
    assert main(["init", str(path), *MISSION, "--erb-model", "AE8/AP8"]) == 0
    before = path.read_bytes()
    assert main(["show", str(path)]) == 0
    assert main(["run", str(path), "--output", str(output)]) == 1
    assert "SpacePy" in capsys.readouterr().err
    assert not output.exists() and path.read_bytes() == before


def test_current_models_share_transport_but_only_ae8_uses_the_four_maps():
    v5 = normative_resource_paths_for_profile(MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN)
    irene = normative_resource_paths_for_profile(MethodologyProfile.OST_WITH_IRENE_ERB)
    assert v5 == irene | {"erb/ae8max.asc", "erb/ae8min.asc", "erb/ap8max.asc", "erb/ap8min.asc"}
    assert not any(name.startswith(("erb/", "stopping/hze_")) for name in irene)
    assert "Мак-Илвейна" in erb_model_title(SourceModelFamily.AE8_AP8_MCILWAIN)
    assert "экспериментальный" in erb_model_title(SourceModelFamily.AE8_AP8)


@pytest.mark.parametrize("mode", ["peak", "cumulative"])
def test_full_mission_is_explicit_and_survives_reload(tmp_path, capsys, mode):
    from radar.core.project_snapshot import calculation_config_from_snapshot, calculation_config_snapshot
    from radar.project_file import project_file_from_dict
    import json

    p = tmp_path / "mission.json"
    assert main(["init", str(p), *MISSION, "--erb-model", "AE9/AP9",
                 "--irene-full-mission", "--assessment-mode", mode]) == 0
    cfg = read_project_file(p).calculation_config
    assert cfg.irene_full_mission
    assert isinstance(build_pipeline_source_models(cfg).erb_model, IreneMissionErbModel)
    assert "весь САС" in calculation_protocol_text(cfg)
    assert main(["show", str(p)]) == 0
    out = capsys.readouterr().out
    assert "весь САС" in out and "10 витков" not in out
    assert ("поканальные максимумы" in out) == (mode == "peak")
    raw = json.loads(p.read_bytes())
    del raw["calculation_config"]["irene_full_mission"]
    raw["calculation_config"].pop("mission_grid_v3", None)
    with pytest.raises(ValueError, match="protocol"):
        project_file_from_dict(raw)
    snapshot = calculation_config_snapshot(cfg)
    for bad in (1, "false", None):
        with pytest.raises(ValueError, match="boolean"):
            calculation_config_from_snapshot({**snapshot, "irene_full_mission": bad})
    del snapshot["irene_full_mission"]
    snapshot.pop("mission_grid_v3", None)
    legacy = calculation_config_from_snapshot(snapshot)
    assert calculation_config_snapshot(legacy) == snapshot
    assert type(build_pipeline_source_models(legacy).erb_model) is IreneErbModel


@pytest.mark.parametrize("flag", ["--irene-full-mission", "--irene-preview", "--irene-fast"])
def test_irene_window_cannot_change_ap8_or_ost(tmp_path, flag):
    for key, choice in (("--erb-model", "AE8/AP8"), ("--profile", "ost")):
        p = tmp_path / "wrong.json"
        assert main(["init", str(p), *MISSION, key, choice, flag]) == 1
        assert not p.exists()


@pytest.mark.parametrize("scenario,grid", [
    ("LEO", (192, 144)), ("GEO", (48, 36)), ("HEO", (192, 144)),
])
def test_configured_maps_use_checked_grid_in_both_modes(scenario, grid):
    from radar.core.types import AssessmentMode
    from scripts.check_erb_sampling import SCENARIOS, build_stage4_reference_config

    for mode in (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE):
        cfg = build_stage4_reference_config(
            SCENARIOS[scenario], mode, profile=MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
        )
        model = build_pipeline_source_models(cfg).erb_model
        assert isinstance(model, McIlwainAe8Ap8ErbModel)
        assert (model.anomaly_samples, model.node_samples) == grid
        assert model.peak_rounds == 9 and model.true_anomaly
