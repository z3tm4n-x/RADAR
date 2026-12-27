from pathlib import Path

import pytest

from radar.__main__ import main
from radar.core.log import LogLevel
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.result import CalculationResult
from radar.erb.irene_replay import IreneBlockReplay
from radar.pipelines.execution import MissionRun
from radar.project_io import calculate_project_file, save_project_file
from radar.shielding.mission_gl4 import MissionGL4
from radar.shielding.resources import proton_table_identity


@pytest.mark.parametrize(
    "opts,expected",
    [
        (["--mission-gl4", "unused"], "--mission-gl4-sha256"),
        (["--mission-gl4-sha256", "0" * 64], "--mission-gl4"),
        (["--irene-blocks", "unused"], "--irene-blocks-sha256"),
        (["--irene-blocks", "unused", "--irene-blocks-sha256", "1" * 64], "требует --mission-gl4"),
        (
            [
                "--mission-gl4",
                "unused",
                "--mission-gl4-sha256",
                "1" * 64,
                "--srim-hze-bundle",
                "unused",
                "--srim-hze-sha256",
                "2" * 64,
            ],
            "требует CATIMA",
        ),
    ],
)
def test_bad_options_do_not_start_calculation(
    opts: list[str], expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", "missing", *opts]) == 1
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("change", ["drop", "response", "blocks", "add"])
def test_changed_mission_never_overwrites_saved_project(change: str, tmp_path: Path) -> None:
    # Non-default profile keeps the I/O guard test independent of local CATIMA/IRENE.
    config = CalculationConfig(
        mission=MissionConfig(launch_year=2026, lifetime_years=5),
        orbit=OrbitConfig.circular(altitude_km=400, inclination_deg=51.6),
        methodology=MethodologyConfig(profile=MethodologyProfile.OST_WITH_GOST_SEP),
    )

    def mission(response: str, blocks: str) -> MissionRun:
        return MissionRun(
            MissionGL4(response * 64, {}, {}, {}), IreneBlockReplay(Path("unused"), blocks * 64)
        )

    original = mission("a", "b")
    result = CalculationResult(config=config).add_log_entry(
        LogLevel.INFO,
        "run",
        "test",
        {
            "proton_stopping": proton_table_identity(),
            **({} if change == "add" else original.details()),
        },
    )
    path = tmp_path / "mission.json"
    save_project_file(path, config, calculation_result=result)
    data = path.read_bytes()
    proposed = {
        "drop": None,
        "response": mission("c", "b"),
        "blocks": mission("a", "c"),
        "add": original,
    }[change]
    with pytest.raises(ValueError, match="GL4"):
        calculate_project_file(path, mission=proposed)
    assert path.read_bytes() == data
