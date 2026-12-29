"""Analytical checks on the independent proton LET shape audit."""

import numpy as np
import pytest

from radar.shielding.resources import load_normative_proton_si_let_table
from scripts.check_proton_let410 import check, inverse_counts, shape


def test_three_branches_and_jumps_in_energy_density():
    # Three full traversals of [1,3], middle one descending with a jump
    # halfway through. Upper LET gets 1+2+8; lower gets 1+4+8.
    s = dict(edges=[1, 3, 4, 5, 7], y=[1, 2, 4, 8])
    result = inverse_counts(s, [1, 3, 5, 7], [1, 3, 1, 3], [1, 2, 3])
    np.testing.assert_array_equal(result, [13, 11])


def test_zero_shield_points_and_flat_runs_on_edges():
    # f(E)=E, [1,2) -> lower; plateaus at L=2 and L=3 both map to upper.
    s = dict(x=[1, 2, 5], edges=None, y=[1, 2, 5])
    result = inverse_counts(s, [1, 2, 3, 4, 5], [1, 2, 2, 3, 3], [1, 2, 3])
    np.testing.assert_array_equal(result, [1.5, 10.5])


def test_equal_integrals_do_not_mask_shape_or_small_channel_error():
    with pytest.raises(ValueError, match="distribution"):
        shape(np.array([1., 3.]), np.array([3., 1.]))
    with pytest.raises(ValueError, match="channels"):
        shape(np.array([1., 2e-15]), np.array([1., 1e-15]))
    with pytest.raises(ValueError, match="unpaired"):
        shape(np.array([1., 0.]), np.array([1., 1e-15]))
    assert shape(np.zeros(2), np.zeros(2))["max_relative"] is None


@pytest.mark.parametrize("model,mode", [("ap8", "peak"), ("sep", "cumulative")])
def test_saved_total_goes_through_diagnostic_table(model, mode):
    s = dict(x=[0.1, 2.], edges=[0.01, 1., 3.], y=[2., 1.])
    stats, edges, centers, y = check(s, model, mode, 1., load_normative_proton_si_let_table())
    assert len(centers) == len(y) == len(edges) - 1
    assert stats["integral"] == pytest.approx(3.98)
    assert stats["l1"] < 1e-12
    assert stats["below_min_share"] == stats["above_max_share"] == 0.


def test_zero_shield_sep_preserves_point_support_and_ap8_requires_bins():
    s = dict(x=[1., 2., 3.], edges=None, y=[2., 3., 1.])
    table = load_normative_proton_si_let_table()
    stats, *_ = check(s, "sep", "peak", 0., table)
    assert stats["integral"] == pytest.approx(4.5)
    with pytest.raises(ValueError, match="basis"):
        check(s, "ap8", "peak", 0., table)
