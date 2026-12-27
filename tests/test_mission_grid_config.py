"""Persist the mission grid choice without changing historical project files."""

from dataclasses import replace
from typing import cast

import pytest

from radar.calculation_protocol import calculation_protocol_snapshot
from radar.calculation_result_snapshot import calculation_result_snapshot
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.project_snapshot import calculation_config_from_snapshot, calculation_config_snapshot
from radar.core.result import CalculationResult
from radar.project_file import ProjectFile, project_file_from_dict, project_file_from_json

AE8 = MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN
IRENE = MethodologyProfile.OST_WITH_IRENE_ERB


def _config(profile: MethodologyProfile) -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(launch_year=2027, lifetime_years=3),
        orbit=OrbitConfig.circular(altitude_km=500, inclination_deg=60),
        methodology=MethodologyConfig(profile=profile),
        irene_full_mission=profile is IRENE,
    )


@pytest.mark.parametrize("profile", [AE8, IRENE])
def test_mission_grid_recorded_in_config_and_protocol(profile: MethodologyProfile) -> None:
    old = _config(profile)
    cfg = replace(old, mission_grid_v3=True)
    snapshot = calculation_config_snapshot(cfg)
    assert snapshot["mission_grid_v3"] is True
    assert calculation_config_from_snapshot(snapshot) == cfg
    project = ProjectFile.create(cfg)
    assert project_file_from_json(project.to_json()) == project
    assert any("GL4" in row["value"] for row in project.calculation_protocol)

    # Neither dropping the flag nor inserting it into an old file may silently
    # change the computation when the original protocol is retained.
    for source, other in ((cfg, old), (old, cfg)):
        data = ProjectFile.create(source).to_dict()
        data["calculation_config"] = calculation_config_snapshot(other)
        with pytest.raises(ValueError, match="protocol"):
            project_file_from_dict(data)

    data = project.to_dict()
    data["calculation_result"] = calculation_result_snapshot(CalculationResult(old))
    with pytest.raises(ValueError, match="result does not match"):
        project_file_from_dict(data)


@pytest.mark.parametrize("schema", ["1.0", "1.1"])
@pytest.mark.parametrize("profile,full", [(AE8, False), (IRENE, False), (IRENE, True)])
def test_old_projects_do_not_infer_grid_from_profile_or_window(
    schema: str, profile: MethodologyProfile, full: bool,
) -> None:
    cfg = replace(_config(profile), irene_full_mission=full)
    project = replace(
        ProjectFile.create(cfg),
        schema_version=schema,
        calculation_protocol=calculation_protocol_snapshot(cfg, schema_version=schema),
    )
    assert "mission_grid_v3" not in calculation_config_snapshot(cfg)
    assert all("GL4" not in row["value"] for row in project.calculation_protocol)
    restored = project_file_from_json(project.to_json())
    assert restored.calculation_config.mission_grid_v3 is False
    assert restored.to_dict() == project.to_dict()


@pytest.mark.parametrize("bad", [0, 1, None, "true", "false", [], {}])
def test_grid_flag_requires_a_real_boolean(bad: object) -> None:
    cfg = _config(AE8)
    snapshot = calculation_config_snapshot(cfg)
    with pytest.raises(ValueError, match="boolean"):
        calculation_config_from_snapshot({**snapshot, "mission_grid_v3": bad})
    with pytest.raises(ValueError, match="boolean"):
        replace(cfg, mission_grid_v3=cast(bool, bad))
    assert calculation_config_from_snapshot({**snapshot, "mission_grid_v3": False}) == cfg


@pytest.mark.parametrize("profile", [p for p in MethodologyProfile if p not in (AE8, IRENE)])
def test_grid_rejects_other_profiles(profile: MethodologyProfile) -> None:
    with pytest.raises(ValueError, match="mission_grid_v3"):
        replace(_config(profile), mission_grid_v3=True)


def test_grid_rejects_ten_orbit_preview() -> None:
    snapshot = calculation_config_snapshot(_config(IRENE))
    del snapshot["irene_full_mission"]
    with pytest.raises(ValueError, match="irene-full-mission"):
        calculation_config_from_snapshot({**snapshot, "mission_grid_v3": True})
