"""Bounded runner axes, immutable inputs and honest qualification flags."""
from __future__ import annotations

from dataclasses import asdict, replace
from importlib.util import module_from_spec, spec_from_file_location
from math import inf, nan
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from radar.core.types import AssessmentMode
from test_gcr_shielding import _tables
from test_proton_output_grid_primary import _source


@pytest.fixture
def runner() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/validate_proton_grid_convergence.py"
    spec = spec_from_file_location("proton_grid_probe_tests", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_plan_has_separate_axes_and_no_fake_secondary_ladder(runner: ModuleType) -> None:
    assert runner.case_plan("primary") == tuple((s, n) for s in (1, 2, 4) for n in (81, 162, 324))
    assert runner.case_plan("default-secondary") == ((2, 81), (4, 81), (4, 162))
    with pytest.raises(ValueError):
        runner.case_plan("adaptive")


def test_comparison_window_is_common_to_every_grid_not_per_case(runner: ModuleType) -> None:
    grids, window, record = runner.output_grids()
    assert set(grids) == {81, 162, 324}
    edges = record["derived_edges_mev"]
    assert window == (max(e[0] for e in edges.values()), min(e[-1] for e in edges.values()))
    assert all(e[0] <= window[0] < window[1] <= e[-1] for e in edges.values())
    assert not record["source_grid_remapped"]
    assert record["new_log_uniform_baseline_not_the_old_nonuniform_81_grid"]


@pytest.mark.parametrize("mode", (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE))
@pytest.mark.parametrize("phase,count,comparisons", (("primary", 9, 24), ("default-secondary", 3, 8)))
def test_real_synthetic_operator_keeps_units_sources_and_comparison_axes(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch,
    mode: AssessmentMode, phase: str, count: int, comparisons: int,
) -> None:
    source = _source(mode)
    sources = {(level, mode): source for level in (1, 2, 4)}
    before = asdict(source)
    original = runner.calculate_gcr_proton_shielding_spectrum
    forwarded: list[dict[str, Any]] = []

    def checked(**kwargs: Any) -> Any:
        forwarded.append(kwargs)
        assert kwargs["spectrum"] is source
        return original(**kwargs)

    monkeypatch.setattr(runner, "calculate_gcr_proton_shielding_spectrum", checked)
    report = runner.run_probe(sources, _tables(), mode=mode, phase=phase,
                              max_seconds=60., progress=lambda _: None)
    assert asdict(source) == before
    assert len(report["cases"]) == len(forwarded) == count
    assert len(report["comparisons"]) == comparisons
    assert {row["axis"] for row in report["comparisons"]} == {"source", "output"}
    assert all(row["secondary_quadrature_closure_claim"] is False for row in report["comparisons"])
    for case, call in zip(report["cases"], forwarded, strict=True):
        assert len(call["proton_output_energy_centers_mev"]) == case["output_bins"]
        assert call["include_secondary_protons"] is (phase == "default-secondary")
        assert call["survival_integration_steps"] == 64
        assert call["secondary_depth_steps"] == 24
        assert call["thickness_g_cm2"] == .1
        for component in case["components"].values():
            assert component["spectrum"]["assessment_mode"] is mode
            assert component["spectrum"]["mission_duration_s"] == source.mission_duration_s
            assert component["measures"]["fully_covered"]
        if phase == "primary":
            assert set(case["components"]) == {"primary", "primary_survived"}
    assert report["status"] == "INCOMPLETE"
    for key in ("normative_export_allowed", "stage4_complete", "physical_accuracy_verified",
                "secondary_quadrature_convergence_verified", "production_defaults_changed",
                "implicit_time_factor_applied", "full_secondary_three_level_convergence_claim"):
        assert report[key] is False


@pytest.mark.parametrize("budget", [0., -1., nan, inf])
def test_invalid_time_budget_fails_before_transport(runner: ModuleType, budget: float) -> None:
    with pytest.raises(ValueError, match="time budget"):
        runner.run_probe({}, _tables(), mode=AssessmentMode.PEAK, phase="primary", max_seconds=budget)


def test_missing_source_and_wrong_mode_fail_closed(runner: ModuleType) -> None:
    with pytest.raises(ValueError, match="Missing actual source"):
        runner.run_probe({}, _tables(), mode=AssessmentMode.PEAK, phase="primary", max_seconds=1.)
    sources = {(1, AssessmentMode.PEAK): _source(AssessmentMode.CUMULATIVE)}
    with pytest.raises(ValueError, match="different assessment mode"):
        runner.run_probe(sources, _tables(), mode=AssessmentMode.PEAK, phase="primary", max_seconds=1.)


def test_time_budget_cannot_silently_issue_partial_report(runner: ModuleType) -> None:
    mode = AssessmentMode.PEAK
    sources = {(s, mode): _source(mode) for s in (1, 2, 4)}
    times = iter((0., 2.))
    with pytest.raises(TimeoutError):
        runner.run_probe(sources, _tables(), mode=mode, phase="primary", max_seconds=1.,
                         clock=lambda: next(times))


@pytest.mark.parametrize(("coarse", "fine", "status", "passed", "relative"), [
    (0., 0., "both_zero", None, None),
    (0., 1., "zero_to_positive", False, 1.),
    (1., 0., "positive_to_zero", False, None),
])
def test_zero_transitions_are_not_marked_one_percent_pass(
    runner: ModuleType, coarse: float, fine: float, status: str, passed: bool | None,
    relative: float | None,
) -> None:
    rows = [{"source_level": s, "output_bins": 81, "input_piecewise_linear_integral": 10.,
             "components": {"secondary": {"measures": {"covered_window_integral": y}}}}
            for s, y in ((2, coarse), (4, fine))]
    row, = runner.comparisons(rows)
    # Stage 4.5: only two zeros are unscored. A change of support fails
    # even if the refined value is zero and the relative error is undefined.
    assert row["zero_status"] == status
    assert row["absolute_relative_to_refined_positive"] == relative
    assert row["strictly_below_one_percent"] is passed
    assert row["secondary_quadrature_closure_claim"] is False


@pytest.mark.parametrize("corruption", ("weight_operator", "depth_steps", "survival_steps", "warnings"))
def test_default_secondary_scope_changes_fail_closed(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, corruption: str,
) -> None:
    original = runner.calculate_gcr_proton_shielding_spectrum

    def corrupted(**kwargs: Any) -> Any:
        result = original(**kwargs)
        spectrum = result.secondary
        if corruption == "warnings":
            spectrum = replace(spectrum, incomplete_reasons=tuple(
                reason for reason in spectrum.incomplete_reasons
                if reason != runner.PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON))
        else:
            key = {"weight_operator": "incident_bin_operator", "depth_steps": "depth_steps",
                   "survival_steps": "survival_integration_steps"}[corruption]
            last = spectrum.transformation_chain[-1]
            params = dict(last.parameters)
            params[key] = "changed_for_test"
            spectrum = replace(spectrum, transformation_chain=(
                *spectrum.transformation_chain[:-1], replace(last, parameters=tuple(params.items()))))
        return replace(result, secondary=spectrum)

    monkeypatch.setattr(runner, "calculate_gcr_proton_shielding_spectrum", corrupted)
    grids, window, _ = runner.output_grids()
    with pytest.raises(ValueError, match="operator differs|warnings were lost"):
        runner.calculate_case(_source(), _tables(), grids[81], window, level=2,
                              phase="default-secondary")
