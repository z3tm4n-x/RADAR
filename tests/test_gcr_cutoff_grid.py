"""Production GCR cutoff guardrails, including real orbit/cycle geometry."""
from dataclasses import replace

import numpy as np
import pytest

from radar.gcr import event_grid
from radar.gcr.cutoff_grid import CutoffGrid, _panels
from radar.gcr.model import OstGcrModel
from radar.shielding.mission_grids import mission_source_models
from radar.solar_activity.model import build_calculation_solar_activity
from scripts.check_gcr_refined411 import band_area
from scripts.run_comparison410 import SCENARIOS


def test_pilot_checks_months_before_maximum_and_leaves_constant_access_alone():
    flat = np.ones((2, 1, 5))
    assert _panels(flat).item() == 1
    assert _panels(flat * 0).item() == 1
    flat[1, 0, :4] = 0
    assert np.all(flat.max(axis=0) == 1.)
    assert _panels(flat).item() > 1


def test_refinement_preserves_lag_brackets_and_tracks_the_real_grid():
    cfg = SCENARIOS["EQ1600"].config("peak")
    solar = build_calculation_solar_activity(cfg)
    model = replace(mission_source_models(cfg, full_protons=True)[1], symbols=("H", "N", "Hg"))
    base = replace(model, cutoff_grid=None)._prepare_event_grid(solar)
    result = model._prepare_event_grid(solar)
    assert result.source_point_evaluations == solar.mission_month_count * sum(
        len(i.energy_grid_mev_per_nucleon) for i in result.ions
    )
    for old, new in zip(base.ions, result.ions, strict=True):
        x, y = old.energy_grid_mev_per_nucleon, new.energy_grid_mev_per_nucleon
        before, trace = dict(old.transformation.parameters), dict(new.transformation.parameters)
        assert set(x) < set(y)
        assert trace["guard_grid_sha256"] == before["guard_grid_sha256"]
        assert trace["inserted_guard_node_count"] == before["inserted_guard_node_count"]
        assert int(trace["cutoff_inserted_node_count"]) == len(y) - len(x)
        assert int(trace["final_node_count"]) == len(y)
        assert trace["cutoff_final_grid_sha256"] == event_grid.grid_sha256(y)
    n = result.ions[1].energy_grid_mev_per_nucleon
    assert any(3000 < e < 3234.4554691226517 for e in n)  # ordinary Q=Z
    assert any(204.6687 < e < 212.8241 for e in n if e not in base.ions[1].energy_grid_mev_per_nucleon)


def test_ten_year_geo_keeps_the_entire_roster_and_gl4_axis_within_budget():
    cfg = SCENARIOS["EQ35786"].config("peak")
    cfg = replace(cfg, mission=replace(cfg.mission, lifetime_years=10))
    solar = build_calculation_solar_activity(cfg)
    model = mission_source_models(cfg, full_protons=True)[1]
    result = model._prepare_event_grid(solar)
    assert len(result.ions) == 92
    assert result.source_point_evaluations <= event_grid.MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS
    assert dict(result.ions[1].transformation.parameters)["cutoff_compact"] == "true"
    proton = replace(model, symbols=("H",))._prepare_event_grid(solar)
    assert result.ions[0] == proton.ions[0]


def test_cutoff_cannot_bypass_lag_guards():
    cfg = SCENARIOS["EQ1600"].config("peak")
    with pytest.raises(ValueError, match="lag brackets"):
        OstGcrModel(cutoff_grid=CutoffGrid(cfg.orbit, cfg.kp))


def test_comparison_clips_only_to_the_requested_band():
    x = np.array([1., 2., 3., 4.])
    y = 2 * x
    assert band_area(x, y, 1., 3.) == (8., 2, True)
    assert band_area(x, y, 1.5, 3.5) == (10., 3, False)
    with pytest.raises(ValueError, match="outside"):
        band_area(x, y, 0., 4.)
