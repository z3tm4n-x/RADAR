import numpy as np
import pytest

from scripts.check_belt_orbit410 import (
    AXES,
    SECONDS,
    UNITS,
    all_turns,
    check_envelope,
    difference,
    validate_grid,
)


def test_peak_is_a_local_envelope_not_an_interpolation_of_maxima():
    x = np.arange(1.0, 6.0)
    knots = (1.0, 3.0, 5.0)
    peak = np.array([3.0, 1.0, 2.0, 1.0, 1.0])
    fluence = np.ones_like(x)
    check_envelope(x, knots, peak, fluence)
    with pytest.raises(ValueError, match="Nonconvex"):
        check_envelope(x, knots, np.array([3.0, 2.6, 2.0, 1.0, 1.0]), fluence)
    with pytest.raises(AssertionError):
        check_envelope(x, knots, peak, np.array([1.0, 1.2, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="above peak"):
        check_envelope(x, knots, peak, 2 * SECONDS * fluence)
    with pytest.raises(ValueError, match="Missing"):
        check_envelope(x[:-1], knots, peak[:-1], fluence[:-1])


def test_compare_uses_intervals_for_maps_and_trapezoids_for_irene():
    r = dict(x=[1.0, 3.0], y=[4.0, 1.0])
    ref = dict(r, y=[2.0, 2.0])
    points = difference(r, ref)
    assert points["reference_integral"] == 4
    assert points["change"] == 0.25
    assert points["over_10"] == 2
    edges = [0.5, 2.0, 4.5]
    bins = difference(dict(r, edges=edges), dict(ref, edges=edges))
    assert bins["reference_integral"] == 8
    assert bins["change"] == 0.5 / 8
    assert bins["absolute_change"] == 5.5 / 8


def test_pending_and_zero_reference_are_not_successful_comparisons(tmp_path):
    assert all_turns(tmp_path, "EQ350", {}, tmp_path) is None
    r = dict(x=[1.0, 3.0], y=[1.0, 0.0])
    result = difference(r, dict(r, y=[0.0, 0.0]))
    assert result["one_zero"] == result["both_zero"] == 1
    assert result["change"] is result["max_relative"] is None


def test_grid_checks_units_ordinates_and_energy_axis():
    x = AXES["electron"][0]
    kind = "maximum_flux"
    r = dict(x=x, y=np.zeros(len(x)), unit=UNITS[kind])
    validate_grid(r, "electron", kind, False)
    for invalid in (
        dict(r, unit=UNITS["mission_fluence"]),
        dict(r, y=np.full(len(x), np.nan)),
        dict(r, x=x[::-1]),
        dict(r, edges=x),
    ):
        with pytest.raises(ValueError):
            validate_grid(invalid, "electron", kind, False)
