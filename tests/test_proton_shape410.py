"""Numerical controls for the 4.10 differential-spectrum comparison."""

from math import fsum
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.check_proton_shape410 import compare


def _curve(x, y, edges=None):
    values = np.asarray(y)
    if edges is None:
        values = (values[:-1] + values[1:]) / 2
    area = fsum(values * np.diff(edges or x))
    return SimpleNamespace(x=x, y=y, bin_edges=edges, integral_conserved=lambda: area)


def test_equal_integrals_can_conceal_swapped_channels():
    a = _curve((1.5, 2.5), (0., 4.), (1., 2., 3.))
    b = _curve((1.5, 2.5), (4., 0.), (1., 2., 3.))
    d = compare(a, b)
    stats = d["native"]
    assert stats["total"] == stats["refined"] == 4.
    assert stats["absolute_sum_over_total"] == 2.
    assert stats["comparable"] == stats["both_zero"] == 0
    assert len(stats["single_zero"]) == 2
    assert not stats["flagged"] and stats["worst_relative"] is None
    assert d["thresholds"][-1] == dict(energy=2., working=4., refined=0.)


def test_nested_knots_are_integrated_before_comparing_a_channel():
    a = _curve((1., 3., 5.), (2., 2., 2.))
    b = _curve((1., 2., 3., 4., 5.), (2., 4., 2., 0., 2.))
    d = compare(a, b)
    assert d["native"]["total"] == d["native"]["refined"] == 8.
    assert d["native"]["absolute_sum_over_total"] == 0.5
    assert d["native"]["over_one_percent"] == 2
    assert len(d["native"]["flagged"]) == 2
    assert d["thresholds"][-1] == dict(energy=2., working=6., refined=5.)


def test_refuse_non_nested_grids_and_a_cut_inside_an_exit_bin():
    with pytest.raises(ValueError, match="nested"):
        compare(_curve((1., 2., 3.), (0., 1., 0.)), _curve((1., 3.), (0., 0.)))
    a = _curve((1.5,), (3.,), (1., 3.))
    with pytest.raises(ValueError, match="bisects"):
        compare(a, a)


def test_zeros_are_not_an_accuracy_measure():
    a = _curve((1., 2.), (0., 0.))
    stats = compare(a, a)["native"]
    assert stats["comparable"] == 0 and stats["both_zero"] == 1
    assert stats["absolute_sum_over_total"] is None
