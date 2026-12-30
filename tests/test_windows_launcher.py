"""Check the portable wizard against the real project parser, without external models."""

from pathlib import Path
import runpy

import pytest

from radar.__main__ import read_project_file


LAUNCHER = Path(__file__).resolve().parents[1] / "packaging/windows/launcher.py"


@pytest.mark.parametrize(
    "model,mode,belt,quantity",
    [
        ("", "", "ae9", "cumulative"),
        ("2", "2", "ae8", "peak"),
        ("3", "1", "ae9", "cumulative"),
    ],
)
def test_create_without_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    model: str, mode: str, belt: str, quantity: str,
) -> None:
    answers = iter([model, mode, "", "", "51,6", "", "", "", "4", "0,1", "0,1 5 7", "2"])
    monkeypatch.setattr("builtins.input", lambda label: next(answers))
    folder = tmp_path / "Новый проект"
    wizard = runpy.run_path(str(LAUNCHER))
    assert wizard["new_project"](folder) == 0
    config = read_project_file(folder / "input.json").calculation_config
    assert config.assessment_mode.value == quantity
    assert belt in config.source_model_selection.erb_model_family.value
    assert config.irene_fast is (model == "")
    assert config.mission_grid_v3
    assert config.kp == 4
    assert config.orbit.inclination_deg == 51.6
    assert tuple(config.shielding.thicknesses_g_cm2) == (0.1, 5.0, 7.0)
    assert not (folder / "result.json").exists()
