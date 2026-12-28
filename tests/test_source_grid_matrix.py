"""Portable true-source refinement and fixed-orbit diagnostic contracts."""
from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
import json
from math import nextafter
from pathlib import Path
from typing import Any

import pytest

from radar.core.products import SpectrumProduct
from radar.core.project import CalculationConfig
from radar.core.spectra import ParticleSpecies, TransformationStep
from radar.core.types import Particle, RadiationProductKind, RadiationSource, SpectrumAxisKind, SpectrumLocation
from radar.core.units import Unit
from radar.core.source_mass import source_mass
from radar.shielding.catima_dataset import CatimaHzeDataset
from radar.sep.model import ost_sep_required_hze_ions
from radar.solar_activity.model import OST_G1_ANNUAL_STEP_MONTHLY_POLICY
from radar.validation import source_grid_matrix as runner
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS
from test_catima_hze_pipeline import options
from hze_fixtures import _product


@pytest.mark.parametrize("factor,count", [(1, 3), (2, 5), (4, 9)])
def test_nested_grids_keep_exact_endpoints(factor: int, count: int) -> None:
    old = (1., 4., 16.)
    new = runner.refine_grid(old, factor)
    assert len(new) == count and new[::factor] == old


@pytest.mark.parametrize("nodes,factor", [((), 1), ((1.,), 1), ((0., 1.), 2),
                                          ((1., float("nan")), 2), ((2., 1.), 2),
                                          ((1., 2.), True), ((1., 2.), 3)])
def test_bad_grid_or_unbounded_factor_rejected(nodes: tuple[float, ...], factor: Any) -> None:
    with pytest.raises(ValueError):
        runner.refine_grid(nodes, factor)


def test_preflight_is_fixed_and_counts_missing_pairs_without_computing_sources() -> None:
    plan = runner.preflight()
    assert plan["requested_hze_case_count"] == 8280
    assert plan["predicted_missing_hze_case_count"] == 504
    assert plan["levels"] == [1, 2]
    assert plan["source_nodes"] == {"1": {"gcr": 81, "sep_hze": 165, "sep_proton": 83},
                                     "2": {"gcr": 161, "sep_hze": 329, "sep_proton": 165}}
    assert plan["orbit_policy"]["kp"] == 3 and not plan["stopping_grid_refined"]
    assert [row["sample_count_per_build"] for row in plan["orbits"]] == [3414647, 219805, 441758]
    for row in plan["orbits"]:
        assert 0 < row["last_cell_s"] < row["actual_step_s"]
        end = (row["sample_count_per_build"] - 1) * row["actual_step_s"] + row["last_cell_s"]
        assert end == row["window_s"] == 157788000
    with pytest.raises(ValueError, match="budget"):
        runner.preflight(max_level=4)
    assert runner.preflight(max_level=4, max_transport_cases=13000)["levels"] == [1, 2, 4]


@pytest.mark.parametrize("kwargs", [{"scenario_names": ()}, {"scenario_names": ("LEO", "LEO")},
                                      {"scenario_names": ("OTHER",)}, {"max_level": True},
                                      {"max_transport_cases": True}, {"max_transport_cases": 0}])
def test_bad_preflight_fails_closed(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        runner.preflight(**kwargs)


def test_budget_failure_precedes_native_or_source_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "load_catima_hze_dataset", lambda *a, **k: pytest.fail("data read"))
    monkeypatch.setattr(runner, "_pins", lambda: pytest.fail("source read"))
    with pytest.raises(ValueError, match="budget"):
        runner.run_source_grid_matrix(Path("absent"), "0"*64, max_transport_cases=1)


@pytest.mark.parametrize("names", [(), ("radar/validation/source_grid_matrix.py",),
                                   ("radar/data/normative/index.json",)])
def test_missing_code_or_data_pins_block_report(
    monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...],
) -> None:
    monkeypatch.setattr(runner, "_runtime_input_hashes", lambda: dict.fromkeys(names, "a" * 64))
    with pytest.raises(RuntimeError, match="Cannot pin"):
        runner._pins()


def test_distinct_zero_cases_and_strict_threshold() -> None:
    assert runner.compare_value(0., 0., 1.)["strictly_below_one_percent"] is None
    assert runner.compare_value(0., 0., 1.)["zero_status"] == "both_zero"
    assert runner.compare_value(0., 1., 10.)["zero_status"] == "zero_to_positive"
    assert runner.compare_value(1., 0., 10.)["absolute_relative_to_previous_positive"] == 1.
    assert runner.compare_value(100., 101., 1000.)["strictly_below_one_percent"] is True
    for pair in ((101., 100.), (99., 100.), (0., 1.), (1., 0.)):
        assert runner.compare_value(*pair, 1000.)["strictly_below_one_percent"] is False
    value = runner.compare_value(2., 3., 100.)
    assert value["absolute_relative_to_previous_positive"] == .5
    assert value["absolute_relative_to_refined_positive"] == 1/3
    assert value["absolute_relative_to_previous_input"] == .01


@pytest.mark.parametrize("values", [(-1., 1., 1.), (1., float("inf"), 1.), (1., 1., -1.)])
def test_bad_comparison_values_rejected(values: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError):
        runner.compare_value(*values)


def test_rare_tail_and_total_have_separate_summaries() -> None:
    row = {"key": "x", "metrics": {"source_integral": runner.compare_value(100., 100.1, 100.),
                                    "let_ge_40": runner.compare_value(1e-8, 2e-8, 100.)}}
    groups = runner._group_summaries([row])
    assert groups["source_input_integral"]["all_comparable_nonzero_metrics_pass"]
    assert not groups["let_threshold_integrals"]["all_comparable_nonzero_metrics_pass"]
    zeros = runner._summary([{"metrics": {"x": runner.compare_value(0., 0., 1.)}}])
    assert not zeros["all_comparable_nonzero_metrics_pass"]
    newly_positive = runner._summary([{"metrics": {"x": runner.compare_value(0., 1., 100.),
                                                    "y": runner.compare_value(100., 100., 100.)}}])
    assert not newly_positive["all_comparable_nonzero_metrics_pass"]
    vanished = runner._summary([{"metrics": {"x": runner.compare_value(1., 0., 100.),
                                           "y": runner.compare_value(100., 100., 100.)}}])
    assert not vanished["all_comparable_nonzero_metrics_pass"]


def test_external_exactness_and_orbital_ulp_boundary() -> None:
    old = _product(x=(1., 4., 16.), y=(1., 2., 3.))
    new = replace(old, spectrum=replace(old.spectrum, x=(1., 2., 4., 8., 16.),
                                       y=(1., 1.5, 2., 2.5, 3.)))
    assert runner.nesting_check((old,), (new,), orbital=False)["exact_ordinate_identity"]
    delta = nextafter(2., float("inf"))
    changed = replace(new, spectrum=replace(new.spectrum, y=(1., 1.5, delta, 2.5, 3.)))
    with pytest.raises(ValueError, match="ordinate changed"):
        runner.nesting_check((old,), (changed,), orbital=False)
    check = runner.nesting_check((old,), (changed,), orbital=True)
    assert check["max_ulp_difference"] == 1 and not check["exact_ordinate_identity"]
    for _ in range(8):
        delta = nextafter(delta, float("inf"))
    changed = replace(new, spectrum=replace(new.spectrum, y=(1., 1.5, delta, 2.5, 3.)))
    with pytest.raises(ValueError, match="ordinate changed"):
        runner.nesting_check((old,), (changed,), orbital=True)


@pytest.mark.parametrize("peak", [False, True])
def test_actual_primary_and_let_metrics_keep_zero_identity_and_missing_case(peak: bool) -> None:
    product = _product(peak=peak, x=(1., 4., 16.), y=(1., 2., 3.))
    result = runner._hze_metrics(product, options().dataset, 0.)
    assert result["zero_energy_identity"] is True
    assert result["metadata_verified"] is True
    assert not result["missing_pair"] and result["status"] == "INCOMPLETE"
    assert result["values"]["represented_integral"] == runner._integral(product)
    assert set(f"let_ge_{t:g}" for t in runner.LET_THRESHOLDS) <= result["values"].keys()
    missing = runner._hze_metrics(product, options(missing=True).dataset, .1)
    assert missing["values"] is None and missing["missing_pair"]
    assert missing["source_integral"] > 0 and not missing["source_exactly_zero_on_declared_grid"]


def _synthetic_sources(level: int) -> tuple[SpectrumProduct, ...]:
    nodes = runner.refine_grid((1., 4., 16.), level)
    records = []
    for source, ions in ((RadiationSource.GCR, range(1, 93)),
                         (RadiationSource.SEP, (1, *(z for z, _ in ost_sep_required_hze_ions())))):
        for peak in (False, True):
            for z in ions:
                product = _product(source=source, peak=peak, x=nodes,
                    y=tuple(0. if source is RadiationSource.GCR and z in (84, 85, 86, 87, 88, 89, 91)
                            else 1/e**2 for e in nodes),
                    location=SpectrumLocation.OUTSIDE_MAGNETOSPHERE,
                    species=ParticleSpecies("H" if z == 1 else f"Z{z}", z, 1 if z == 1 else z*2),
                    trace=(str(float(max(1, z*2))),))
                if z == 1:
                    product = replace(product, spectrum=replace(product.spectrum,
                        particle=Particle.PROTON, x_unit=Unit.MEV,
                        axis_kind=SpectrumAxisKind.KINETIC_ENERGY,
                        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE))
                records.append(product)
    return tuple(records)


@pytest.fixture
def injected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str, list[int]]:
    path = tmp_path / "bundle.json"
    path.write_bytes(b"synthetic")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = CatimaHzeDataset(digest, {}, {"points_per_decade": 100})
    monkeypatch.setattr(runner, "load_catima_hze_dataset", lambda *a, **k: dataset)
    monkeypatch.setattr(runner, "_pins", lambda: {"synthetic.py": "a"*64})
    calls = []

    def sources(level: int) -> tuple[SpectrumProduct, ...]:
        calls.append(level)
        return _synthetic_sources(level)

    def orbit(products: tuple[SpectrumProduct, ...], config: CalculationConfig) -> tuple[tuple[SpectrumProduct, ...], dict[str, Any]]:
        assert config.kp == 3 and config.mission.lifetime_years == 5
        name = next(s.name for s in STAGE4_REFERENCE_SCENARIOS if s.orbit == config.orbit)
        row = next(r for r in runner.preflight()["orbits"] if r["scenario"] == name)
        trace = {"parameters": tuple(runner._expected_orbit_parameters(row, "gcr").items()),
                 "model": "synthetic", "model_version": "1", "kp": 3, "incomplete_reasons": ()}
        sep = dict(trace, parameters=tuple(runner._expected_orbit_parameters(row, "sep").items()))
        return tuple(replace(p, spectrum=replace(p.spectrum, location=SpectrumLocation.ON_ORBIT,
                                                y=tuple(y*.5 for y in p.spectrum.y))) for p in products), {
                                                    "gcr": trace, "sep": sep}

    monkeypatch.setattr(runner, "_source_products", sources)
    monkeypatch.setattr(runner, "_on_orbit", orbit)
    return path, digest, calls


def test_complete_injected_matrix_reuses_actual_source_results_and_preserves_every_missing_case(
    injected: tuple[Path, str, list[int]],
) -> None:
    path, digest, calls = injected
    report = runner.run_source_grid_matrix(path, digest)
    assert calls == [1, 2]
    assert len(report["external_source_states"]) == 2 and len(report["scenarios"]) == 3
    assert not report["normative_export_allowed"] and not report["stage4_complete"]
    assert "gcr_lag_boundary_grid" not in report
    assert report["hze_comparison_summary"]["missing_case_count"] == 4140
    for scenario in report["scenarios"]:
        for level in scenario["levels"]:
            assert len(level["on_orbit_sources"]) == 234
            assert len(level["hze_cases"]) == 1380
            assert all(c["missing_pair"] and c["values"] is None for c in level["hze_cases"])
            assert len(level["hze_aggregates"]) == 36
        assert scenario["comparisons"][0]["source_summary"]["at_or_above_one_percent"] > 0
        assert scenario["levels"][1]["nesting"]["exact_ordinate_identity"]
    assert json.dumps(report, sort_keys=True, allow_nan=False) == json.dumps(
        runner.run_source_grid_matrix(path, digest, gcr_lag_boundary_grid=False),
        sort_keys=True, allow_nan=False)


def test_missing_or_duplicate_source_roster_rejected() -> None:
    products = _synthetic_sources(1)
    runner._assert_roster(products)
    for changed in (products[:-1], (*products, products[0])):
        with pytest.raises(ValueError, match="roster"):
            runner._assert_roster(changed)


def test_empty_nesting_wrong_product_kind_and_other_sources_are_rejected() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        runner.nesting_check((), (), orbital=False)
    products = _synthetic_sources(1)
    bad = replace(products[0])
    object.__setattr__(bad, "kind", RadiationProductKind.PEAK_FLUX)
    with pytest.raises(ValueError, match="contract"):
        runner._assert_roster((bad, *products[1:]))
    bad = replace(products[0], spectrum=replace(products[0].spectrum, source=RadiationSource.ERB))
    with pytest.raises(ValueError, match="roster"):
        runner._assert_roster((bad, *products[1:]))
    fine = list(_synthetic_sources(2))
    object.__setattr__(fine[0], "kind", RadiationProductKind.PEAK_FLUX)
    with pytest.raises(ValueError, match="kind changed"):
        runner.nesting_check(products, tuple(fine), orbital=False)


def test_orbit_policy_drift_and_missing_traces_are_rejected() -> None:
    row = runner.preflight(("GEO",))["orbits"][0]
    trace = {"kp": 3, "parameters": tuple(runner._expected_orbit_parameters(row, "gcr").items()),
             "model": "synthetic", "model_version": "1", "incomplete_reasons": ()}
    traces = {"gcr": trace, "sep": dict(trace, parameters=runner._expected_orbit_parameters(row, "sep"))}
    runner._assert_orbit_policy(traces, row, traces)
    for changed in ({"gcr": trace}, {**traces, "gcr": {**trace, "kp": 4}},
                    {**traces, "gcr": {**trace, "parameters": ()}}):
        with pytest.raises(ValueError):
            runner._assert_orbit_policy(changed, row, traces)
    with pytest.raises(ValueError, match="policy changed"):
        runner._assert_orbit_policy({**traces, "gcr": {**trace, "model_version": "2"}}, row, traces)


def test_aggregate_denominator_keeps_nonzero_missing_input() -> None:
    cases = [{"mode": "peak", "source": "gcr", "shield_g_cm2": 1., "z": 2,
              "values": {"source_integral": 10., "supported_exit_integral": 5.}},
             {"mode": "peak", "source": "gcr", "shield_g_cm2": 1., "z": 84,
              "source_integral": 30., "values": None}]
    rows = runner._aggregates(cases)
    row = next(r for r in rows if r["mode"] == "peak" and r["source"] == "gcr" and r["shield_g_cm2"] == 1.)
    assert row["values"]["source_integral"] == 40.
    assert row["values"]["supported_exit_integral"] == 5.
    assert row["values"]["missing_pair_input_integral"] == 30.
    assert row["missing_ions"] == [84] and row["status"] == "INCOMPLETE"


def test_input_or_code_changes_prevent_report(injected: tuple[Path, str, list[int]], monkeypatch: pytest.MonkeyPatch) -> None:
    path, digest, _ = injected
    count = 0

    def pins() -> dict[str, str]:
        nonlocal count
        count += 1
        return {"synthetic.py": str(count)*64}

    monkeypatch.setattr(runner, "_pins", pins)
    with pytest.raises(ValueError, match="changed during"):
        runner.run_source_grid_matrix(path, digest, scenario_names=("GEO",))


def test_refined_orbit_nesting_is_checked_before_transport(
    injected: tuple[Path, str, list[int]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, digest, _ = injected
    original = runner._on_orbit
    calls = 0

    def altered(products: tuple[SpectrumProduct, ...], config: CalculationConfig) -> tuple[tuple[SpectrumProduct, ...], dict[str, Any]]:
        nonlocal calls
        calls += 1
        rows, trace = original(products, config)
        if calls == 2:
            value = rows[0].spectrum.y[0]
            for _ in range(9):
                value = nextafter(value, float("inf"))
            changed = replace(rows[0], spectrum=replace(rows[0].spectrum,
                y=(value, *rows[0].spectrum.y[1:])))
            rows = (changed, *rows[1:])
        return rows, trace

    monkeypatch.setattr(runner, "_on_orbit", altered)
    monkeypatch.setattr(runner, "_hze_metrics", lambda *a, **k: pytest.fail("transport before orbit checks"))
    with pytest.raises(ValueError, match="ordinate changed"):
        runner.run_source_grid_matrix(path, digest, scenario_names=("GEO",))
    assert calls == 2


def test_cli_exclusive_check_and_deterministic_gzip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "report.json.gz"
    report = {"normative_export_allowed": False, "hze_comparison_summary": {}, "value": 1.25}
    monkeypatch.setattr(runner, "run_source_grid_matrix", lambda *a, **k: report)
    args = ["--bundle", "unused", "--sha256", "0"*64, "--scenario", "GEO", "--output", str(output)]
    assert runner.main(args) == 0
    assert json.loads(gzip.decompress(output.read_bytes())) == report
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        runner.main(args)
    assert output.read_bytes() == original


def test_actual_models_re_evaluate_midpoints_not_linear_interpolation(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON",
                 "DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON",
                 "DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV"):
        monkeypatch.setattr(runner, name, (100., 200., 400.))
    old = runner._selected(runner._source_products(1))
    new = runner._selected(runner._source_products(2))
    runner._assert_roster(old)
    assert runner.nesting_check(old, new, orbital=False)["exact_ordinate_identity"]
    indexed = [runner._index(p) for p in (old, new)]
    for key in ("gcr:peak:2", "sep:cumulative:26"):
        a, b = [items[key].spectrum for items in indexed]
        interpolated = a.y[0]+(a.y[1]-a.y[0])*(b.x[1]-a.x[0])/(a.x[1]-a.x[0])
        assert b.y[1] != pytest.approx(interpolated, rel=1e-5)


def _event_product(product: SpectrumProduct, level: int, guards: tuple[float, ...]) -> SpectrumProduct:
    base = runner.refine_grid(getattr(runner, "DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON"), level)
    nodes = tuple(sorted(set(base) | set(guards)))
    species = product.spectrum.species
    assert species is not None and species.atomic_number is not None
    parameters = {
        "policy": runner.GCR_LAG_GRID_POLICY, "source_timeline_policy": OST_G1_ANNUAL_STEP_MONTHLY_POLICY,
        "source_month_count": "60", "base_node_count": str(len(base)),
        "final_node_count": str(len(nodes)), "annual_crossing_event_count": str(len(guards)//2),
        "annual_crossing_candidate_count": str(len(guards)//2),
        "inserted_guard_node_count": str(len(nodes)-len(base)),
        "guard_node_count": str(len(guards)), "solar_timeline_changed": "false",
        "source_formula_re_evaluation": "every_month_at_every_union_node",
        "non_adjacent_bracket_count": "0",
        "max_bracket_relative_width": repr((guards[-1]-guards[0])/guards[0] if guards else 0.),
        "floating_guard_policy": "verified_production_predicate_sides_local_neighbour_audit",
        "literal_source_mass_to_charge": str(source_mass(product.spectrum)/species.atomic_number),
        "base_grid_sha256": runner._node_hash(base), "guard_grid_sha256": runner._node_hash(guards),
        "guard_energies_mev_per_nucleon": json.dumps(list(guards), separators=(",", ":")),
    }
    original = tuple(t for t in product.spectrum.transformation_chain if t.name != runner.GCR_LAG_GRID_STEP)
    step = TransformationStep(runner.GCR_LAG_GRID_STEP, "1", tuple(parameters.items()))
    return replace(product, spectrum=replace(product.spectrum, x=nodes,
        y=tuple(1/e**2 if any(product.spectrum.y) else 0. for e in nodes),
        transformation_chain=(*original, step)))


def test_event_preflight_is_opt_in_and_counts_conservative_work_without_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_source_products", lambda *a, **k: pytest.fail("source evaluation"))
    original = runner.preflight()
    assert original == runner.preflight(gcr_lag_boundary_grid=False)
    assert "gcr_lag_boundary_grid" not in original
    plan = runner.preflight(gcr_lag_boundary_grid=True, max_level=4, max_transport_cases=13000)
    assert plan["requested_hze_case_count"] == 12420
    assert plan["gcr_lag_grid_policy"] == "annual_wlag_crossing_bracket_union"
    assert plan["gcr_lag_grid_node_bounds"]["max_node_month_evaluations_all_levels"] == 3*10000000
    with pytest.raises(ValueError, match="explicit bool"):
        runner.preflight(gcr_lag_boundary_grid=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("guards", [(3., nextafter(3., float("inf"))),
                                   (2., nextafter(2., float("inf"))),
                                   (4., nextafter(4., float("inf"))), ()])
def test_event_nesting_uses_exact_node_membership_and_fixed_guards(
    monkeypatch: pytest.MonkeyPatch, guards: tuple[float, ...],
) -> None:
    monkeypatch.setattr(runner, "DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON", (1., 4., 16.))
    product = _synthetic_sources(1)[0]
    old, new = [_event_product(product, n, guards) for n in (1, 2)]
    check = runner.nesting_check((old,), (new,), orbital=False, gcr_lag_boundary_grid=True,
                                previous_level=1, refined_level=2)
    assert check["exact_ordinate_identity"] and check["old_nodes_checked"] == len(old.spectrum.x)
    if guards:
        with pytest.raises(ValueError, match="energy nodes"):
            runner.nesting_check((old,), (new,), orbital=False)
    at = new.spectrum.x.index(old.spectrum.x[1])
    changed_y = list(new.spectrum.y)
    changed_y[at] = nextafter(changed_y[at], float("inf"))
    changed = replace(new, spectrum=replace(new.spectrum, y=tuple(changed_y)))
    with pytest.raises(ValueError, match="ordinate changed"):
        runner.nesting_check((old,), (changed,), orbital=False, gcr_lag_boundary_grid=True,
                             previous_level=1, refined_level=2)
    assert runner.nesting_check((old,), (changed,), orbital=True, gcr_lag_boundary_grid=True,
        previous_level=1, refined_level=2)["max_ulp_difference"] == 1
    for _ in range(8):
        changed_y[at] = nextafter(changed_y[at], float("inf"))
    changed = replace(new, spectrum=replace(new.spectrum, y=tuple(changed_y)))
    with pytest.raises(ValueError, match="ordinate changed"):
        runner.nesting_check((old,), (changed,), orbital=True, gcr_lag_boundary_grid=True,
                             previous_level=1, refined_level=2)


def test_changed_guards_and_unexpected_nodes_fail_before_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON", (1., 4., 16.))
    product = _synthetic_sources(1)[0]
    old = _event_product(product, 1, (3., nextafter(3., float("inf"))))
    changed = _event_product(product, 2, (5., nextafter(5., float("inf"))))
    with pytest.raises(ValueError, match="guards or source policy changed"):
        runner.nesting_check((old,), (changed,), orbital=False, gcr_lag_boundary_grid=True,
                             previous_level=1, refined_level=2)
    proper = _event_product(product, 2, (3., nextafter(3., float("inf"))))
    extra_nodes = tuple(sorted((*proper.spectrum.x, 6.)))
    extra = replace(proper, spectrum=replace(proper.spectrum, x=extra_nodes,
        y=tuple(1/e**2 for e in extra_nodes)))
    missing = replace(proper, spectrum=replace(proper.spectrum,
        x=proper.spectrum.x[:2]+proper.spectrum.x[3:], y=proper.spectrum.y[:2]+proper.spectrum.y[3:]))
    for bad in (extra, missing):
        with pytest.raises(ValueError, match="Actual GCR event grid"):
            runner.nesting_check((old,), (bad,), orbital=False, gcr_lag_boundary_grid=True,
                                 previous_level=1, refined_level=2)
    with pytest.raises(ValueError, match="consecutive fixed"):
        runner.nesting_check((old,), (proper,), orbital=False, gcr_lag_boundary_grid=True)


@pytest.mark.parametrize("name,value", [("guard_grid_sha256", "0"*64),
    ("base_node_count", "0"), ("final_node_count", "0"), ("source_month_count", "1"),
    ("annual_crossing_candidate_count", "4097"), ("literal_source_mass_to_charge", "99"),
    ("guard_energies_mev_per_nucleon", "[NaN]"), ("guard_energies_mev_per_nucleon", "[true]"),
    ("guard_energies_mev_per_nucleon", "[3,3]"), ("guard_energies_mev_per_nucleon", "[0]")])
def test_event_trace_rejects_bad_hash_counts_physics_and_guards(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str,
) -> None:
    monkeypatch.setattr(runner, "DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON", (1., 4., 16.))
    product = _event_product(_synthetic_sources(1)[0], 1, (3., nextafter(3., float("inf"))))
    steps = product.spectrum.transformation_chain
    last = replace(steps[-1], parameters=tuple((k, value if k == name else v) for k,v in steps[-1].parameters))
    bad = replace(product, spectrum=replace(product.spectrum, transformation_chain=(*steps[:-1], last)))
    with pytest.raises(ValueError):
        runner._gcr_event_grid_info(bad, 1)


def test_opt_in_injected_matrix_keeps_all_modes_missing_pairs_and_sep_unchanged(
    injected: tuple[Path, str, list[int]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, digest, calls = injected
    monkeypatch.setattr(runner, "DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON", (1., 4., 16.))

    def sources(level: int, *, gcr_lag_boundary_grid: bool = False) -> tuple[SpectrumProduct, ...]:
        assert gcr_lag_boundary_grid
        calls.append(level)
        result = []
        for p in _synthetic_sources(level):
            if p.spectrum.source is RadiationSource.GCR:
                assert p.spectrum.species is not None and p.spectrum.species.atomic_number is not None
                edge = 3.  # Synthetic inputs deliberately all share literal A/Z=2.
                p = _event_product(p, level, (edge, nextafter(edge, float("inf"))))
            result.append(p)
        return tuple(result)

    monkeypatch.setattr(runner, "_source_products", sources)
    result = runner.run_source_grid_matrix(path, digest, scenario_names=("GEO",), max_level=4,
                                          gcr_lag_boundary_grid=True)
    assert calls == [1, 2, 4] and result["gcr_lag_boundary_grid"]
    assert not result["normative_export_allowed"] and not result["production_defaults_changed"]
    assert len(result["scenarios"][0]["comparisons"]) == 2
    for ext, orbit in zip(result["external_source_states"], result["scenarios"][0]["levels"], strict=True):
        counts = ext["actual_source_nodes"]
        assert counts == orbit["actual_source_nodes"]
        assert counts["by_source"]["gcr"]["product_count"] == 184
        assert counts["by_source"]["sep"]["product_count"] == 50
        assert counts["gcr_unique_mass_to_charge_count"] == 1
        assert counts["gcr_source_node_month_evaluations"] == 60*92*(len(runner.refine_grid((1.,4.,16.),ext["level"]))+2)
        assert len(orbit["hze_cases"]) == 1380
        assert all(r["values"] is None and r["missing_pair"] for r in orbit["hze_cases"])
        assert sum(r["source_exactly_zero_on_declared_grid"] for r in orbit["hze_cases"]) == 84
        original_sep = runner._index(tuple(p for p in _synthetic_sources(ext["level"])
                                           if p.spectrum.source is RadiationSource.SEP))
        for p in ext["sources"]:
            if p["key"].startswith("sep:"):
                assert tuple(p["product"]["spectrum"]["x"]) == original_sep[p["key"]].spectrum.x
                assert tuple(p["product"]["spectrum"]["y"]) == original_sep[p["key"]].spectrum.y


def test_cli_forwards_event_opt_in_only_when_requested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def calculate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["gcr_lag_boundary_grid"])
        return {"hze_comparison_summary": {}, "normative_export_allowed": False}

    monkeypatch.setattr(runner, "run_source_grid_matrix", calculate)
    for enabled in (False, True):
        argv = ["--bundle", "unused", "--sha256", "0"*64, "--scenario", "GEO", "--output",
                str(tmp_path / f"{enabled}.json.gz")]
        if enabled:
            argv.append("--gcr-lag-boundary-grid")
        assert runner.main(argv) == 0
    assert seen == [False, True]


def test_actual_opt_in_models_preserve_sep_and_re_evaluate_gcr_guard_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bounded real-model integration: three GCR species, four base points, no
    # orbit samples, stopping bundle or transport. Separate tests cover rosters.
    for name in ("DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON",
                 "DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON",
                 "DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV"):
        monkeypatch.setattr(runner, name, (20., 25., 30., 35.))
    factory = getattr(runner, "source_model_instances_for_pipeline_config")

    def selected_factory(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        sep, gcr, erb = factory(*args, **kwargs)
        return sep, replace(gcr, symbols=("H", "Fe", "Mn")), erb

    monkeypatch.setattr(runner, "source_model_instances_for_pipeline_config", selected_factory)
    original = runner._index(runner._selected(runner._source_products(1)))
    coarse = runner._selected(runner._source_products(1, gcr_lag_boundary_grid=True))
    fine = runner._selected(runner._source_products(2, gcr_lag_boundary_grid=True))
    assert runner.nesting_check(coarse, fine, orbital=False, gcr_lag_boundary_grid=True,
        previous_level=1, refined_level=2)["exact_ordinate_identity"]
    inventory = runner._event_node_inventory(coarse, 1)
    assert inventory["by_source"]["gcr"]["product_count"] == 6
    assert inventory["by_source"]["sep"]["product_count"] == 50
    for product in coarse:
        old = original[runner._key(product)]
        if product.spectrum.source is RadiationSource.SEP:
            assert product == old
        else:
            s = product.spectrum
            assert len(s.x) > len(old.spectrum.x)
            assert tuple(s.y[s.x.index(e)] for e in old.spectrum.x) == old.spectrum.y
            assert s.incomplete_reasons == old.spectrum.incomplete_reasons
    left, right = 28.271775997032396, 28.2717759970324
    # A boundary in a monthly lag state need not create a jump in the
    # maximum of total flux over 60 months. Evaluate each guard as an explicit
    # ordinary source node and compare both physical mission products exactly.
    monkeypatch.setattr(runner, "DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON", (left, right))
    explicit = runner._index(runner._selected(runner._source_products(1)))
    guarded = runner._index(coarse)
    for key in ("gcr:peak:26", "gcr:cumulative:26"):
        fe = guarded[key].spectrum
        assert explicit[key].spectrum.x == (left, right)
        assert tuple(fe.y[fe.x.index(e)] for e in (left, right)) == explicit[key].spectrum.y
