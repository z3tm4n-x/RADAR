"""Opt-in real source evaluation on mission-wide per-ion event grids."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
from math import isfinite
from typing import Any, TypedDict, cast

import pytest

import radar.gcr.event_grid as planner
import radar.gcr.model as model_module
from radar.core.spectra import ParticleSpecies
from radar.core.types import AssessmentMode, SpectrumQuantity
from radar.gcr.lag_boundaries import OstLagBoundarySearch, find_ost_lag_boundaries
from radar.gcr.model import GcrModelInput, OstGcrModel, OST_GCR_NORMATIVE_ION_ROSTER_REASON_PREFIX
from radar.gcr.parameters import GCR_ELEMENT_SYMBOLS
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS, build_stage4_reference_config


class _BaseModelParameters(TypedDict):
    energy_grid_mev_per_nucleon: tuple[float, ...]
    symbols: tuple[str, ...]


def model_input() -> GcrModelInput:
    config = build_stage4_reference_config(STAGE4_REFERENCE_SCENARIOS[0], AssessmentMode.PEAK)
    return GcrModelInput(config.mission, build_calculation_solar_activity(config))


def trace(spectrum: Any) -> dict[str, str]:
    steps = [s for s in spectrum.transformation_chain if s.name == planner.EVENT_GRID_TRACE_NAME]
    assert len(steps) == 1
    return dict(steps[0].parameters)


def test_default_false_preserves_results_and_metadata_exactly() -> None:
    args: _BaseModelParameters = {"energy_grid_mev_per_nucleon": (20., 25., 30., 35.), "symbols": ("Fe", "Mn")}
    implicit = OstGcrModel(**args)
    explicit = OstGcrModel(**args, lag_boundary_grid=False)
    assert implicit.calculate(model_input()) == explicit.calculate(model_input())
    assert implicit.calculate_source_spectra(model_input()) == explicit.calculate_source_spectra(model_input())
    assert all(not any(s.name == planner.EVENT_GRID_TRACE_NAME for s in p.spectrum.transformation_chain)
               for p in implicit.calculate(model_input()).products)


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_flag_is_an_immutable_explicit_bool(value: Any) -> None:
    with pytest.raises(ValueError, match="explicit bool"):
        OstGcrModel(lag_boundary_grid=value)
    model = OstGcrModel(symbols=("Fe",), lag_boundary_grid=True)
    with pytest.raises(FrozenInstanceError):
        model.lag_boundary_grid = False  # type: ignore[misc]


def test_opt_in_requires_a_real_mission_timeline_but_constructor_does_not_run_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_module, "calculate_ost_gcr_source_spectra_outside_magnetosphere",
                        lambda **kw: pytest.fail("constructor/source ran before preflight"))
    model = OstGcrModel(symbols=("Fe",), lag_boundary_grid=True)
    with pytest.raises(ValueError, match="full mission solar timeline"):
        model.calculate_source_spectra()
    inp = model_input()
    with pytest.raises(ValueError, match="full mission solar timeline"):
        model.calculate(GcrModelInput(inp.mission))


@pytest.mark.parametrize("changes", [
    {"symbols": ()}, {"symbols": ("Fe", "Fe")}, {"symbols": ("unknown",)},
    {"energy_grid_mev_per_nucleon": ()}, {"energy_grid_mev_per_nucleon": (1.,)},
    {"energy_grid_mev_per_nucleon": (2., 1.)}, {"energy_grid_mev_per_nucleon": (1., float("nan"))},
])
def test_invalid_event_grid_constructor_fails_closed(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        OstGcrModel(lag_boundary_grid=True, **changes)


def test_discovery_is_once_per_literal_ratio_not_per_month(monkeypatch: pytest.MonkeyPatch) -> None:
    original = find_ost_lag_boundaries
    calls: list[float] = []

    def counted(**kw: Any) -> OstLagBoundarySearch:
        calls.append(kw["literal_mass_to_charge"])
        assert "mission_month_indices" not in kw  # Entire actual mission, not just launch month.
        return original(**kw)

    monkeypatch.setattr(planner, "find_ost_lag_boundaries", counted)
    result = OstGcrModel(energy_grid_mev_per_nucleon=(20., 25., 30., 35.),
                         symbols=("He", "C", "Fe"), lag_boundary_grid=True).calculate(model_input())
    assert len(calls) == len(set(calls)) == 2  # Literal He/C both have A/Z=2.
    assert len(result.products) == 18
    for symbol in ("He", "C", "Fe"):
        spectra = [p.spectrum for p in result.products if cast(ParticleSpecies, p.spectrum.species).symbol == symbol]
        assert len({s.x for s in spectra}) == 1 and all(all(isfinite(y) for y in s.y) for s in spectra)
        for spectrum in spectra:
            data = trace(spectrum)
            assert data["source_month_count"] == "60"
            assert data["source_timeline_policy"] == "ost_g1_annual_step_12_months"
            assert data["policy"] == planner.EVENT_GRID_POLICY
            assert any(OST_GCR_NORMATIVE_ION_ROSTER_REASON_PREFIX in r for r in spectrum.incomplete_reasons)


def test_guards_are_re_evaluated_and_old_differential_nodes_are_exact() -> None:
    base = (20., 25., 30., 35.)
    inp = model_input()
    ordinary = OstGcrModel(energy_grid_mev_per_nucleon=base, symbols=("Fe", "Mn"))
    enabled = replace(ordinary, lag_boundary_grid=True)
    old, new = ordinary.calculate(inp), enabled.calculate(inp)
    old_by_identity = {(cast(ParticleSpecies, p.spectrum.species).symbol, p.spectrum.quantity): p.spectrum for p in old.products}
    new_by_identity = {(cast(ParticleSpecies, p.spectrum.species).symbol, p.spectrum.quantity): p.spectrum for p in new.products}
    assert old_by_identity.keys() == new_by_identity.keys()
    for identity, spectrum in new_by_identity.items():
        previous = old_by_identity[identity]
        data = trace(spectrum)
        guards = tuple(json.loads(data["guard_energies_mev_per_nucleon"]))
        assert spectrum.x == tuple(sorted(set(base) | set(guards)))
        assert planner.grid_sha256(base) == data["base_grid_sha256"]
        assert planner.grid_sha256(guards) == data["guard_grid_sha256"]
        assert int(data["final_node_count"]) == len(spectrum.x)
        assert int(data["annual_crossing_event_count"]) > 0
        assert (spectrum.x[0], spectrum.x[-1]) == (20., 35.)
        assert spectrum.incomplete_reasons == previous.incomplete_reasons
        for field in ("species", "x_unit", "y_unit", "angular_basis", "temporal_basis",
                      "assessment_mode", "mission_duration_s", "model_reference"):
            assert getattr(spectrum, field) == getattr(previous, field)
        if spectrum.quantity in (SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
                                 SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
                                 SpectrumQuantity.DIFFERENTIAL_FLUENCE):
            assert tuple(spectrum.y[spectrum.x.index(e)] for e in base) == previous.y
    assert new_by_identity[("Fe", SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX)].x != new_by_identity[("Mn", SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX)].x
    fe = new_by_identity[("Fe", SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX)]
    left, right = 28.263817482602366, 28.26381748260237
    # This boundary changes W(t - delay) in month 59. Keep the jump check
    # on the monthly main component; the peak of main+NEK+AKL need not jump.
    direct = OstGcrModel(energy_grid_mev_per_nucleon=(left, right), symbols=("Fe",))
    assert inp.solar_activity is not None
    by_month = [direct._source_spectra_for_month(inp.solar_activity, i).ion("Fe")
                for i in range(inp.solar_activity.mission_month_count)]
    main_left, main_right = by_month[59].main.y
    assert main_right / main_left > 1.29
    for j, energy in enumerate((left, right)):
        assert fe.y[fe.x.index(energy)] == max(s.total.y[j] for s in by_month)


def test_full_roster_does_not_acquire_singleton_roster_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    # This test isolates assembly/contract behavior; real event detection is tested above.
    def no_events(**kw: Any) -> OstLagBoundarySearch:
        return OstLagBoundarySearch(kw["energy_bounds_mev_per_nucleon"], kw["literal_mass_to_charge"],
                                    tuple(range(60)), (), 2, 0)

    monkeypatch.setattr(planner, "find_ost_lag_boundaries", no_events)
    inp = model_input()
    result = OstGcrModel(energy_grid_mev_per_nucleon=(20., 35.), lag_boundary_grid=True).calculate_source_spectra(inp)
    assert tuple(ion.symbol for ion in result.ions) == GCR_ELEMENT_SYMBOLS
    assert len(result.ions) == 92
    assert not any(OST_GCR_NORMATIVE_ION_ROSTER_REASON_PREFIX in r
                   for spectrum in result.all_component_spectra for r in spectrum.incomplete_reasons)
    assert all(trace(s)["annual_crossing_event_count"] == "0" for s in result.all_component_spectra)


@pytest.mark.parametrize("constant,limit", [
    ("MAX_EVENT_GRID_COORDINATE_EVALUATIONS", 1),
    ("MAX_EVENT_GRID_CANDIDATES", 1),
    ("MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS", 1),
])
def test_global_budget_failures_precede_monthly_source_evaluation(
    constant: str, limit: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = OstGcrModel(energy_grid_mev_per_nucleon=(20., 35.), symbols=("Fe",), lag_boundary_grid=True)
    monkeypatch.setattr(planner, constant, limit)
    monkeypatch.setattr(model_module, "calculate_ost_gcr_source_spectra_outside_magnetosphere",
                        lambda **kw: pytest.fail("source evaluated before failed preflight"))
    with pytest.raises(ValueError, match="budget"):
        model.calculate(model_input())


def test_final_grid_node_budget_precedes_source_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    model = OstGcrModel(energy_grid_mev_per_nucleon=(20., 35.), symbols=("Fe",), lag_boundary_grid=True)
    monkeypatch.setattr(planner, "MAX_EVENT_GRID_NODES_PER_ION", 2)
    monkeypatch.setattr(model_module, "calculate_ost_gcr_source_spectra_outside_magnetosphere",
                        lambda **kw: pytest.fail("source evaluated before node cap"))
    with pytest.raises(ValueError, match="node budget"):
        model.calculate(model_input())


def test_real_full_domain_model_handles_month17_float_jitter_in_all_products() -> None:
    result = OstGcrModel(symbols=("Fe", "Mn"), lag_boundary_grid=True).calculate(model_input())
    assert len(result.products) == 12
    assert all(all(isfinite(y) and y >= 0 for y in p.spectrum.y) for p in result.products)
    assert all(int(trace(p.spectrum)["non_adjacent_bracket_count"]) > 0 for p in result.products)
    assert all(0 < float(trace(p.spectrum)["max_bracket_relative_width"]) < 1e-12
               for p in result.products)


def test_guard_set_is_independent_of_base_density_with_fixed_timeline_and_endpoints() -> None:
    inp = model_input()
    assert inp.solar_activity is not None
    plans = [planner.build_ost_event_grid_plan(base_grid=grid, symbols=("Fe", "Mn"),
                                             solar_activity=inp.solar_activity)
             for grid in ((20., 25., 30., 35.), (20., 22.5, 25., 27.5, 30., 32.5, 35.))]
    for old, new in zip(plans[0].ions, plans[1].ions):
        a, b = dict(old.transformation.parameters), dict(new.transformation.parameters)
        assert a["guard_grid_sha256"] == b["guard_grid_sha256"]
        assert a["guard_energies_mev_per_nucleon"] == b["guard_energies_mev_per_nucleon"]
        assert set(old.energy_grid_mev_per_nucleon) <= set(new.energy_grid_mev_per_nucleon)
