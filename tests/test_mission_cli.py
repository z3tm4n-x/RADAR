from dataclasses import replace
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
from scripts.check_mission_project import Curve, check_sum


@pytest.mark.parametrize("recorded", [False, True])
def test_reference_audit_still_requires_pins_for_both_grid_generations(
    tmp_path: Path, recorded: bool,
) -> None:
    from radar.core.types import AssessmentMode
    from radar.validation.stage4_spectra import (
        STAGE4_REFERENCE_SCENARIOS,
        build_stage4_reference_config,
    )
    from scripts import check_mission_project as check

    cfg = build_stage4_reference_config(
        STAGE4_REFERENCE_SCENARIOS[0], AssessmentMode.PEAK,
        profile=MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
    )
    cfg = replace(cfg, mission_grid_v3=recorded)
    path = tmp_path / "input.json"
    save_project_file(path, cfg, calculation_result=CalculationResult(cfg))
    with pytest.raises(ValueError, match="Missing mission pins"):
        check.audit(path, ({}, {}, {}, {}), None)


def test_mission_sum_reports_overlap_residual_and_excludes_zero_pairs() -> None:
    # The first and last bins of the wider input extend beyond the common window.
    inputs: list[Curve] = [
        ((0.0, 2.0, 5.0, 8.0), (3.0, 0.0, 1.0)),
        ((1.0, 2.0, 4.0, 6.0), (1.0, 0.0, 2.0)),
    ]
    total = ((1.0, 2.0, 4.0, 6.0), (4.0, 0.0, 2.5 * (1 + 1e-12)))
    result = check_sum(total, inputs)
    assert result["sum_positive_bins"] == 2
    assert result["sum_both_zero_bins"] == 1
    assert result["sum_max_relative"] == pytest.approx(1e-12, abs=1e-15)


def test_mission_sum_no_score_for_all_zero_bins() -> None:
    zero = ((1.0, 2.0, 3.0), (0.0, 0.0))
    assert check_sum(zero, [zero, zero]) == {
        "sum_positive_bins": 0,
        "sum_both_zero_bins": 2,
        "sum_max_relative": None,
    }


@pytest.mark.parametrize(("actual", "expected"), [(0.0, 1e-30), (1e-30, 0.0), (1.01, 1.0)])
def test_mission_sum_rejects_unpaired_zero_or_wrong_density(actual: float, expected: float) -> None:
    edges = (1.0, 2.0)
    with pytest.raises(ValueError, match="sum"):
        check_sum((edges, (actual,)), [(edges, (expected,)), (edges, (0.0,))])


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
