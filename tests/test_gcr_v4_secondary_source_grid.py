"""Numerical controls for isolating the source grid at fixed exit-energy bins."""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module
from math import fsum, inf, nan
from pathlib import Path
from types import ModuleType

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as BASE
from radar.core.types import AssessmentMode, Particle, RadiationSource, SpectrumQuantity
from radar.core.units import Unit
from radar.shielding.proton_al_secondary import _SingleIncidentResponse
from test_gcr_v4_proton_density import archived_sources


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("check_gcr_v4_secondary_source_grid")


def _broken_line() -> Spectrum1D:
    return Spectrum1D(
        x=(1., 3., 9.), y=(5., 1., 7.), x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUENCE, quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        particle=Particle.PROTON, source=RadiationSource.GCR, model="linear-control",
        assessment_mode=AssessmentMode.CUMULATIVE, mission_duration_s=12345.,
    )


def test_linear_replay_preserves_both_slopes_and_time_basis(runner: ModuleType) -> None:
    s = _broken_line()
    grid = (1., 1.25, 2.5, 3., 3.1875, 6., 7.5, 9.)
    replayed = runner.linear_resample(s, grid)
    assert replayed.x == grid
    # j(E)=7-2E up to E=3, then j(E)=E-2; this is not interpolation in log E.
    assert replayed.y == (5., 4.5, 2., 1., 1.1875, 4., 5.5, 7.)
    assert replayed.x_unit == s.x_unit and replayed.y_unit == s.y_unit
    assert replayed.assessment_mode == s.assessment_mode
    assert replayed.mission_duration_s == 12345.
    # Exact area 6+24=30, and the reaction-weighted area for toy K(E)=E is also
    # independent of redundant knots. Use closed-form first moments for each
    # linear panel, not the source-grid integrator or an output-bin summation.
    def moments(x: tuple[float, ...], y: tuple[float, ...]) -> tuple[Fraction, Fraction]:
        terms = [(Fraction(a), Fraction(b), Fraction(u), Fraction(v))
                 for a, b, u, v in zip(x[:-1], x[1:], y[:-1], y[1:], strict=True)]
        return (
            sum(((b-a)*(u+v)/2 for a, b, u, v in terms), Fraction()),
            sum(((b-a)*((2*a+b)*u+(a+2*b)*v)/6 for a, b, u, v in terms), Fraction()),
        )

    # From the antiderivatives [7E²/2-2E³/3] and [E³/3-E²].
    assert moments(replayed.x, replayed.y) == moments(s.x, s.y) == (Fraction(30), Fraction(518, 3))


@pytest.mark.parametrize("grid", [
    (1., 2., 9.),             # Losing an existing kink changes the same-function control.
    (1., 3., 8.),             # Cutting the upper limit is not point densification.
    (.5, 1., 3., 9.),         # Nor is extending the lower limit.
    (1., 3., 3., 9.), (1., 4., 3., 9.), (1., nan, 3., 9.),
])
def test_invalid_interpolant_replay_is_rejected(runner: ModuleType, grid: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        runner.linear_resample(_broken_line(), grid)


def test_counts_use_physical_overlap_not_centres_or_full_outer_widths(runner: ModuleType) -> None:
    # In [3,11], the overlap lengths of the four exit bins are [0,1,6,1].
    # `0` means no intersection with the reporting window, not missing reaction data.
    assert runner.window_counts((101., 5., 2., 7.), (1., 2., 4., 10., 14.), (3., 11.)) == (0., 5., 12., 7.)


def test_shape_and_threshold_states_are_not_replaced_by_summed_difference(runner: ModuleType) -> None:
    # A finite change in BOTH directions, one newly occupied and one emptied
    # bin. The absolute binwise variation is 8, not the signed difference 2.
    result = runner.compare_counts((0., 2., 5., 0.), (0., 0., 4., 5.))
    assert result["reference_integral"] == 7.
    assert result["candidate_integral"] == 9.
    assert result["signed_relative_to_reference"] == pytest.approx(2/7)
    assert result["normalized_l1_relative_to_reference"] == pytest.approx(8/7)
    assert {k: result[k] for k in ("both_zero", "positive_to_zero", "both_positive",
                                    "zero_to_positive")} == {
        "both_zero": 1, "positive_to_zero": 1, "both_positive": 1, "zero_to_positive": 1,
    }


@pytest.mark.parametrize(("candidate", "both_zero", "new"), [
    ((0., 0.), 2, 0), ((1., 0.), 1, 1),
])
def test_zero_reference_has_no_percentage(
    runner: ModuleType, candidate: tuple[float, ...], both_zero: int, new: int,
) -> None:
    result = runner.compare_counts((0., 0.), candidate)
    assert result["signed_relative_to_reference"] is None
    assert result["normalized_l1_relative_to_reference"] is None
    assert result["both_zero"] == both_zero
    assert result["zero_to_positive"] == new
    assert result["positive_to_zero"] == result["both_positive"] == 0


def test_equal_counts_on_different_output_grids_are_not_directly_interchangeable(runner: ModuleType) -> None:
    # Refining the *exit* grid leaves the total for a flat physical density
    # unchanged. Bin-by-bin comparison must not zip/truncate different lengths.
    a = runner.window_counts((5., 5.), (1., 3., 5.), (2., 4.))
    b = runner.window_counts((5., 5., 5.), (1., 2., 3., 5.), (2., 4.))
    assert fsum(a) == fsum(b) == 10.
    with pytest.raises(ValueError):
        runner.compare_counts(a, b)


@pytest.mark.parametrize(("y", "edges", "window"), [
    ((nan, 1.), (1., 2., 3.), (1., 3.)), ((1., -1.), (1., 2., 3.), (1., 3.)),
    ((1., 2.), (1., 2.), (1., 2.)), ((1., 2.), (1., 3., 2.), (1., 2.)),
    ((1., 2.), (1., 2., inf), (1., 2.)), ((1., 2.), (1., 2., 3.), (2., 1.)),
    ((1., 2.), (1., 2., 3.), (.5, 2.)), ((1., 2.), (1., 2., 3.), (2., 3.5)),
])
def test_invalid_exit_witness_fails_before_it_yields_counts(
    runner: ModuleType, y: tuple[float, ...], edges: tuple[float, ...], window: tuple[float, float],
) -> None:
    with pytest.raises(ValueError):
        runner.window_counts(y, edges, window)


@pytest.mark.parametrize("counts", [(nan,), (-1.,), (inf,)])
def test_invalid_counts_cannot_make_a_passing_comparison(runner: ModuleType, counts: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        runner.compare_counts((1.,), counts)


def _batch() -> dict[str, object]:
    # This is a *complete execution* of an intentionally incomplete physical
    # model. Unknown regions above reaction data and capped depth partitioning
    # must not be interpreted as measured zeros, or conflated with a short run.
    return {
        "status": "INCOMPLETE", "normative_export_allowed": False,
        "physical_accuracy_verified": False, "implicit_time_factor_applied": False,
        "planned_response_evaluations": 1212, "response_evaluations": 1212,
        "primitive_response_evaluations": 1212, "source_count": 3,
        "common_source_node_count": 321, "depth_partition_strategy": "shared_legacy",
        "subdivisions": 1, "whole_source_nodes_retained_in_partition": True,
        "source_grid_remapped": False,
        "response_cache_scope": "one_invocation_fixed_tables_shield_output_and_depth_policy",
        "response_evaluation_unit": "vector_exit_spectrum_response",
        "omitted_unsupported_intervals": 350, "depth_partition_budget_exceeded": True,
    }


def test_complete_numerical_execution_need_not_claim_complete_physics(runner: ModuleType) -> None:
    runner.validate_batch(_batch(), 1212)


@pytest.mark.parametrize(("key", "changed"), [
    ("response_evaluations", 1211), ("primitive_response_evaluations", 1213),
    ("planned_response_evaluations", 944), ("common_source_node_count", 161),
    ("source_count", 2), ("source_grid_remapped", True), ("subdivisions", 2),
    ("implicit_time_factor_applied", True), ("depth_partition_strategy", "per_bin"),
    ("whole_source_nodes_retained_in_partition", False),
    ("physical_accuracy_verified", True), ("normative_export_allowed", True),
])
def test_partial_or_mixed_numerical_experiment_cannot_be_validated(
    runner: ModuleType, key: str, changed: object,
) -> None:
    batch = _batch()
    batch[key] = changed
    with pytest.raises(ValueError):
        runner.validate_batch(batch, 1212)


def test_runner_integrates_three_distinct_curves_on_one_response_grid(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real v4 source/calculation pathway with a *synthetic* response: two
    # separate exit bins receive the independent moments ∫j dE and ∫E j dE,
    # restricted to old source knots well within reaction-table support.
    # This checks orchestration and weighting, not a physical nuclear yield.
    lo, hi = BASE[12], BASE[19]
    energies: set[float] = set()

    def fake_response(*, entrance_energy_mev: float, output_centers_mev: tuple[float, ...],
                      **_: object) -> _SingleIncidentResponse:
        e = entrance_energy_mev
        assert e not in energies
        energies.add(e)
        assert len(output_centers_mev) == 161
        ys = [0.] * 161
        if lo < e < hi:
            ys[32], ys[33] = 1., e
        return _SingleIncidentResponse(tuple(ys), (e, e), (e, e), False, 0, 1, False)

    monkeypatch.setattr(runner, "sources", archived_sources)
    monkeypatch.setattr(runner.panels, "_single_incident_secondary_response", fake_response)
    report = runner.run()
    assert len(energies) == report["planned_vector_responses"] == 1212  # Not 3 × 1212.
    assert report["transport_evaluated"] and not report["normative_export_allowed"]
    records, outputs = report["sources"], report["outputs"]
    # Use exact antiderivatives doubly anchored at the original tabulated
    # j(E) of each source, not sampled production reaction energies/weights.
    for name in ("coarse_161", "fine_321", "coarse_linear_on_321"):
        x, y = records[name]["x_mev"], records[name]["y_per_mev"]
        i, k = x.index(lo), x.index(hi)
        panels = tuple(zip(x[i:k], x[i+1:k+1], y[i:k], y[i+1:k+1], strict=True))
        area = fsum((b-a)*(u+v)/2 for a, b, u, v in panels)
        moment = fsum((b-a)*((2*a+b)*u+(a+2*b)*v)/6 for a, b, u, v in panels)
        counts = outputs[name]["counts_cm_minus2"]
        assert counts[32:34] == pytest.approx((area, moment), rel=5e-14)
        assert sum(c > 0 for c in counts) == 2
    coarse, fine, linear = (outputs[n]["counts_cm_minus2"]
                            for n in ("coarse_161", "fine_321", "coarse_linear_on_321"))
    assert linear == pytest.approx(coarse, rel=5e-14)
    assert fine[32] != pytest.approx(coarse[32], rel=1e-8)
