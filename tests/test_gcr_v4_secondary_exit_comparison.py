from decimal import Decimal as D
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def metrics(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_gcr_v4_secondary_exit_grid

    return compare_gcr_v4_secondary_exit_grid


def test_shifted_bins_same_integral_not_same_shape(metrics: ModuleType) -> None:
    # On [1,4] the two represented densities equal (1,1,3) and (1,2,2);
    # their signed difference vanishes while the L1 difference is 2 particles.
    a = metrics.Histogram(tuple(map(D, (0, 3, 5))), tuple(map(D, (1, 3))))
    b = metrics.Histogram(tuple(map(D, (1, 2, 4, 6))), tuple(map(D, (1, 2, 7))))
    row = metrics.compare_band(a, b, D(1), D(4))
    assert row["coarse"] == [0, 5, 9]
    assert row["fine"] == [5, 5, 5]
    assert row["signed_relative_to_coarse"] == 0
    assert row["histogram_l1_relative_to_coarse"] == pytest.approx(2 / 5)
    assert row["signed_relative_envelope_without_subbin_shape"] == [pytest.approx(-4 / 9), None]


def test_single_partially_intersected_bin_is_not_counted_twice(metrics: ModuleType) -> None:
    hist = metrics.Histogram((D(0), D(8)), (D(4),))
    assert hist.band(D(2), D(3)) == metrics.Mass(D(4), D(0), D(32))
    assert hist.band(D(0), D(8)) == metrics.Mass(D(32), D(32), D(32))


def test_nonuniform_reconstruction_edges_and_nonnegativity_bound(metrics: ModuleType) -> None:
    a = metrics.Histogram(tuple(map(D, (0, 1, 3, 5, 6))), tuple(map(D, (2, 5, 3, 1))))
    b = metrics.Histogram(tuple(map(D, (0, 2, 3, 4, 6))), tuple(map(D, (4, 6, 2, 1))))
    row = metrics.compare_band(a, b, D(1), D(5))
    assert row["coarse"] == [16, 16, 16]
    assert row["fine"] == [8, 13, 18]
    assert row["signed_relative_envelope_without_subbin_shape"] == [-0.5, 0.125]
    assert row["signed_relative_to_coarse"] == pytest.approx(-3 / 16)
    assert row["histogram_l1_relative_to_coarse"] == pytest.approx(5 / 16)
    assert metrics.l1(b, a, D(1), D(5)) == D(5)


def test_empty_tail_is_not_its_own_percentage_reference(metrics: ModuleType) -> None:
    a = metrics.Histogram(tuple(map(D, (1, 2, 3))), tuple(map(D, (2, 0))))
    b = metrics.Histogram(tuple(map(D, (1, 2, 3))), tuple(map(D, (1, 4))))
    row = metrics.compare_band(a, b, D(2), D(3))
    assert row["coarse"] == [0, 0, 0] and row["fine"] == [4, 4, 4]
    assert row["signed_relative_to_coarse"] is None
    assert row["histogram_l1_relative_to_coarse"] is None
    assert row["signed_relative_envelope_without_subbin_shape"] == [None, None]
    assert row["integral_check_without_subbin_shape"] == "no_nonzero_reference"
    with pytest.raises(ValueError):
        metrics.compare_band(a, b, D(0), D(2))


@pytest.mark.parametrize(
    ("candidate", "result"),
    [
        ("100.999", "within_one_percent_for_all_edge_allocations"),
        ("101", "outside_one_percent_for_all_edge_allocations"),
        ("99", "outside_one_percent_for_all_edge_allocations"),
    ],
)
def test_strict_one_percent_when_no_edge_bin_is_cut(
    metrics: ModuleType, candidate: str, result: str
) -> None:
    edges = (D(1), D(2))
    a = metrics.Histogram(edges, (D(100),))
    b = metrics.Histogram(edges, (D(candidate),))
    assert metrics.compare_band(a, b, *edges)["integral_check_without_subbin_shape"] == result


def test_direct_comparison_uses_child_sum_and_rejects_mismatched_cuts(metrics: ModuleType) -> None:
    ends = list(map(float, metrics.BANDS))
    split = [ends[0]]
    for lo, hi in zip(ends, ends[1:]):
        split.extend([(lo + hi) / 2, hi])
    n = len(ends) - 1
    counts = [2.0, 4.0] * n
    direct = {
        **metrics.SETTINGS,
        "schema": "radar.gcr-v4-explicit-exit-bands.v1",
        "transport_evaluated": True,
        "normative_export_allowed": False,
        "status": "INCOMPLETE",
        "physical_accuracy_verified": False,
        "unit": "cm^-2",
        "source_xy_sha256": metrics.SOURCE_DIGESTS["fine_321"],
        "incident_nodes_sha256": metrics.GL4_SHA,
        "common_window_mev": [ends[0], ends[-1]],
        "planned_vector_responses_per_layout": 1212,
        "incident_panel_class_counts": {
            "evaluate": 303,
            "omitted_unsupported": 298,
            "source_zero": 20,
        },
        "depth_partition_preflight": {
            k: {"budget_exceeded": True, "extra_knots": 0}
            for k in ("standard161", "standard321", "broad", "nested")
        },
        "band_edges_mev": ends,
        "split_edges_mev": split,
        "band_counts_cm_minus2": [5] * n,
        "split_counts_cm_minus2": counts,
        "split_recombined_counts_cm_minus2": [6] * n,
        "depth_policy": "standard_shared_legacy_frozen_no_additional_crossings",
        "diagnostics": {k: {"vector_responses": 1212} for k in ("broad", "nested")},
    }
    row = {"coarse": [3.0, 4.0, 8.0], "fine": [3.0, 5.0, 8.0]}
    old = {"bands": [row] * n, "window": {"coarse": [0, 4 * n, 8 * n], "fine": [0, 5 * n, 8 * n]}}
    joined = metrics.with_direct(old, direct)
    assert joined["window"]["direct_children_sum"] == 6 * n
    assert joined["bands"][0]["direct_children_change_relative_to_parent"] == pytest.approx(0.2)
    assert joined["bands"][0]["fine_hist_change_relative_to_direct_children"] == pytest.approx(
        -1 / 6
    )
    with pytest.raises(ValueError):
        metrics.with_direct(old, {**direct, "split_recombined_counts_cm_minus2": [5] * n})
    split[2] = 3.125
    with pytest.raises(ValueError):
        metrics.with_direct(old, direct)


@pytest.mark.parametrize(
    ("edges", "density"),
    [
        ((1, 1, 3), (1, 1)),
        ((1, 3), (1, 2)),
        ((1, 2), (-1,)),
        ((1, 2), ("NaN",)),
    ],
)
def test_invalid_histograms_are_not_treated_as_zero(
    metrics: ModuleType, edges: tuple[int, ...], density: tuple[int | str, ...]
) -> None:
    with pytest.raises(ValueError):
        metrics.Histogram(tuple(map(D, edges)), tuple(map(D, density)))
