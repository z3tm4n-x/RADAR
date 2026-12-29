"""Numerical contracts of the paired GCR benchmark (no transport invoked)."""

import numpy as np
import pytest

from scripts.check_gcr_transport411 import measure, run, timing


def curve(x, y):
    return np.array(x, dtype=float), np.array(y, dtype=float)


def test_refinement_integrates_new_nodes_on_old_intervals():
    old = curve([1, 3, 5], [1, 1, 1])
    new = curve([1, 2, 3, 4, 5], [1, 2, 1, 0, 1])
    stats, _ = measure(old, new, points=True)
    assert stats["area_a"] == stats["area_b"] == 4
    assert stats["relative"] == stats["max_old_node_delta"] == 0
    assert stats["l1"] == 0.5
    assert stats["worst_share"] == 0.25
    assert stats["cell_a"] == 2 and stats["cell_b"] == 3


def test_bin_density_tail_is_not_renormalized_or_interpolated():
    old = curve([1, 2, 5], [4, 0])
    new = curve([1, 2, 3, 5], [4, 1, 2])
    stats, (tail,) = measure(old, new, cuts=(2,))
    assert stats["zeros_changed"] == 1
    assert tail == dict(cut=2, area_a=0, area_b=5, relative=None, delta=5, share=1.25)
    with pytest.raises(ValueError, match="missing exact LET cut"):
        measure(old, new, cuts=(3,))


@pytest.mark.parametrize("edges", ([1, 2.01, 5], [0, 2, 5], [1, 2, 4], [1, 2, 2]))
def test_rejects_mismatched_or_invalid_grids(edges):
    with pytest.raises(ValueError):
        measure(curve([1, 2, 5], [1, 2]), curve(edges, [1, 2]))


def test_zero_baseline_never_reports_spurious_agreement():
    stats, _ = measure(curve([1, 2], [0]), curve([1, 2], [1]))
    assert stats["relative"] is stats["l1"] is stats["worst_share"] is None
    assert stats["delta"] == stats["zeros_changed"] == 1


def test_prepared_rows_are_not_a_cached_matrix():
    meta = dict(setup_s=1, joint_s=2, gcr_s=3, total_s=6, reused=3000, computed=0)
    assert not timing(meta, "a")["matrix_hit_a"]
    assert timing(dict(meta, reused=0), "b")["matrix_hit_b"]


def test_population_refuses_an_external_response_folder(tmp_path):
    with pytest.raises(ValueError, match="cannot populate"):
        run(tmp_path / "run", tmp_path, populate=True)
    assert not list(tmp_path.iterdir())
