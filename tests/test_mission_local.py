"""Regressions for the packaged, mission-specific GL4 response."""

from dataclasses import replace
from math import sqrt
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pytest

from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.erb.irene import IreneMissionErbModel
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel
from radar.gcr.cutoff_grid import CutoffGrid
from radar.gcr.model import OstGcrModel
from radar.gcr.penetration import apply_ost_geomagnetic_penetration_to_gcr_products
from radar.pipelines.execution import JointSources, build_pipeline_source_models, resolve_mission
from radar.pipelines.sep_source_products import (
    apply_ost_geomagnetic_penetration_to_sep_products,
    apply_sep_penetration,
)
from radar.shielding import mission_local as local
from radar.shielding import proton_al_secondary as inner
from radar.shielding.mission_native import LIB, Responses
from radar.shielding.mission_grids import mission_grids, mission_source_models, proton_windows
from radar.sep.model import OstSepModel
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from radar.solar_activity.model import build_calculation_solar_activity


def config(*, irene: bool = False) -> CalculationConfig:
    profile = (MethodologyProfile.OST_WITH_IRENE_ERB if irene
               else MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN)
    return CalculationConfig(
        mission=MissionConfig(launch_year=2026, lifetime_years=5),
        orbit=OrbitConfig.circular(altitude_km=400, inclination_deg=51.6),
        methodology=MethodologyConfig(profile=profile),
        mission_grid_v3=True, irene_full_mission=irene,
    )


def test_joint_source_traces_and_all_ion_statistics_match_separate_calls() -> None:
    cfg = replace(config(), mission=MissionConfig(launch_year=2026, lifetime_years=1),
                  orbit=OrbitConfig.circular(35786., 0.))
    sources = JointSources(cfg, build_pipeline_source_models(cfg))
    both = sources.access
    assert both is sources.access
    assert apply_sep_penetration(
        penetration=both.sep, products=sources.sep.products,
    ) == apply_ost_geomagnetic_penetration_to_sep_products(config=cfg, products=sources.sep.products)
    products = sources.gcr.products
    assert apply_ost_geomagnetic_penetration_to_gcr_products(
        config=cfg, products=products, _joint_access=both,
    ) == apply_ost_geomagnetic_penetration_to_gcr_products(config=cfg, products=products)
    for other in (replace(cfg, kp=9), replace(cfg, orbit=OrbitConfig.circular(400., 51.6))):
        with pytest.raises(ValueError, match="does not match"):
            apply_ost_geomagnetic_penetration_to_gcr_products(
                config=other, products=products, _joint_access=both,
            )


def test_local_recipe_uses_actual_epoch_and_checked_refinements() -> None:
    cfg = config()
    axes = local._axes(cfg)
    assert set(axes["gcr2"]) <= set(axes["gcr4"])
    assert set(mission_grids().gcr_base) <= set(axes["gcr2"])
    assert axes["gcr2"][-1] == axes["gcr4"][-1] == 100_000.0
    assert len(axes["sep2"]) == 761 and len(axes["ap8"]) == 36
    archived = mission_grids().sep_proton
    assert len(archived) == 165
    assert set(archived) <= set(axes["sep2"]) <= set(axes["sep4"])
    assert [e for e in archived if e <= 1000] == [e for e in axes["sep2"] if e <= 1000]
    assert axes["sep2"][-1] == axes["sep4"][-1] == 100_000.0
    assert axes["sep2"][472] == archived[-1]
    windows = proton_windows(full_protons=True)
    assert windows["sep"][-1] == windows["gcr"][-1] == 100_000.0
    other = replace(cfg, mission=replace(cfg.mission, launch_year=2025))
    assert local._axes(other)["gcr2"] != axes["gcr2"]
    assert resolve_mission(replace(cfg, mission_grid_v3=False), None) is None
    ae8 = build_pipeline_source_models(cfg)
    ae9 = build_pipeline_source_models(config(irene=True))
    assert isinstance(ae8.sep_model, OstSepModel) and isinstance(ae9.sep_model, OstSepModel)
    assert ae8.sep_model.energy_grid_mev == ae9.sep_model.energy_grid_mev == axes["sep2"]
    assert isinstance(ae8.erb_model, McIlwainAe8Ap8ErbModel)
    assert (ae8.erb_model.anomaly_samples, ae8.erb_model.node_samples) == (384, 288)
    assert isinstance(ae9.erb_model, IreneMissionErbModel) and ae9.erb_model.scale == 2
    for model in (ae8.gcr_model, ae9.gcr_model):
        assert isinstance(model, OstGcrModel) and model.lag_boundary_grid
    with pytest.raises(ValueError, match="grids"):
        build_pipeline_source_models(cfg, sep_energy_grid_mev=(1.0, 2.0))


def test_local_gl4_matches_orbital_proton_axis_and_keeps_archived_grid() -> None:
    cfg = replace(config(), orbit=OrbitConfig.circular(1600., 0.), kp=5)
    solar = build_calculation_solar_activity(cfg)
    axes = local._axes(cfg)
    working = mission_source_models(cfg)[1]
    control = mission_source_models(cfg, level=4)[1]
    archived = mission_source_models(cfg, full_protons=False)[1]
    assert working.cutoff_grid == CutoffGrid(cfg.orbit, cfg.kp)
    assert control.cutoff_grid is archived.cutoff_grid is None
    assert archived.proton_energy_grid_mev is None

    def hydrogen_axis(model: OstGcrModel) -> tuple[float, ...]:
        plan = replace(model, symbols=("H",))._prepare_event_grid(solar)
        assert plan is not None
        return plan.ions[0].energy_grid_mev_per_nucleon

    assert axes["gcr2"] == hydrogen_axis(working)
    assert axes["gcr4"] == tuple(sorted(set(hydrogen_axis(control)).union(axes["gcr2"])))


def test_missing_native_does_not_fall_back_to_centers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(local, "LIB", tmp_path / "missing")
    with pytest.raises(ValueError, match="GL4"):
        resolve_mission(config(), None)


def test_joint_exit_grid_resolves_slowed_protons_without_duplicate_ap8_edges() -> None:
    from radar.core.constants import DEFAULT_SHIELD_THICKNESSES_G_CM2

    windows = proton_windows(full_protons=True)
    assert all(grid[0] == 0.01 for grid in windows.values())
    assert proton_windows()["ap8"][0] == 0.1  # Original AP8 input, not a 10 keV map.
    for edge in windows["ap8"]:
        if 0.1 <= edge < 0.9:
            assert edge in windows["sep"] and edge in windows["gcr"]
    table = load_normative_proton_al_range_table()
    edges = sorted({e for grid in windows.values() for e in grid if e <= 1.0})
    for d in DEFAULT_SHIELD_THICKNESSES_G_CM2:
        mapped = [table.energy_at_range(table.range_at_energy(e) + d) for e in edges]
        assert np.all(np.diff(mapped) > 0)


def test_basis_never_smears_ap8_or_extrapolates() -> None:
    grid = (1.0, 2.0, 4.0)
    assert local._basis(grid, 1, 2, binned=True) == ((0, 1, 1),)
    assert local._basis(grid, 2, 3, binned=False) == ((1, 1, 0.5), (2, 0, 0.5))
    assert local._basis(grid, 4, 5, binned=False) == ()
    with pytest.raises(ValueError, match="boundary"):
        local._basis(grid, 1.5, 3, binned=True)


@pytest.mark.parametrize("d", [0.3, 0.5, 1.5, 2.0, 0.73])
def test_packaged_response_matches_python_on_extra_depths(d: float) -> None:
    if not LIB.is_file():
        pytest.skip("Install the native wheel or build the editable project first")
    s = load_normative_proton_al_range_table()
    k = load_normative_secondary_proton_kernel()
    xs = k.nonelastic_cross_section
    assert xs is not None
    edges = (0.1, 0.5, 1.0, 3.0, 10.0, 50.0, 150.0, 200.0)
    centers = tuple(sqrt(a * b) for a, b in zip(edges, edges[1:]))
    ref = inner._single_incident_secondary_response(
        entrance_energy_mev=35.0, output_centers_mev=centers, output_edges_mev=edges,
        thickness_g_cm2=d, depth_steps=24, survival_integration_steps=64,
        stopping_table=s, kernel=k, optical_depth_table=inner._build_nonelastic_optical_depth_table(
            stopping_table=s, cross_section_table=xs,
        ),
        incident_energy_knots=inner._secondary_incident_energy_knots(kernel=k, stopping_table=s),
        reuse_birth_survival_partition=True,
    )
    row = Responses().compute([35.0], d, edges, 1, 1)[0]
    assert row[-1] == ref.attenuation_missing
    np.testing.assert_allclose(row[:-1], ref.counts, rtol=2e-12, atol=0)


@pytest.mark.parametrize("depth,exceeded", [(0.73, True), (1e-6, False)])
def test_all_sources_share_one_response_per_depth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, depth: float, exceeded: bool,
) -> None:
    if not LIB.is_file():
        pytest.skip("Install the native wheel or build the editable project first")
    monkeypatch.setattr(local, "prepared_directory", lambda: tmp_path / "empty")
    cfg = config(irene=True)
    cfg = replace(
        cfg, mission=replace(cfg.mission, launch_year=2027, lifetime_years=2),
        shielding=replace(cfg.shielding, thicknesses_g_cm2=(depth,)),
    )
    mission = resolve_mission(cfg, None)
    assert mission and isinstance(mission.gl4, local.LocalMissionGL4)
    gl4 = mission.gl4
    calls = []

    def constant(
        energies: list[float], d: float, edges: tuple[float, ...], halves: int, workers: int,
    ) -> NDArray[np.float64]:
        calls.append(d)
        # One emitted proton per incident proton, always in the first common bin.
        response = np.zeros((len(energies), len(edges)))
        response[:, 0] = 1.0
        return response

    monkeypatch.setattr(gl4.engine, "compute", constant)
    for name in ("sep2", "gcr2", "ap8", "ap9"):
        r = gl4._response(name, depth)
        assert r.depth_budget_exceeded is exceeded
        axis = gl4.inputs[name]
        assert not r.cut150.any() and not any(r.missing)
        integrated = float(r.counts.sum() + r.below.sum() + r.outside.sum())
        assert integrated == pytest.approx(axis[-1] - axis[0], rel=2e-14)
    assert calls == [depth]
    with pytest.raises(ValueError, match="matching"):
        gl4._response("sep2", 0.3)
