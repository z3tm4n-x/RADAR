"""Small analytical controls for the 4.10.2 proton audits."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_protons_al410 as replay
from scripts.check_primary_al410 import AL_ATOMS_PER_GRAM_BARN, compare, counts, project


def test_point_segments_and_native_intervals_have_different_measures():
    cuts = [0, 1, 2, 2, 4, 5]
    binned = dict(edges=[1, 3, 4], y=[4, 1])
    points = dict(edges=None, x=[1, 3, 4], y=[2, 6, 1])
    np.testing.assert_array_equal(counts(binned, cuts), [0, 4, 0, 5, 0])
    np.testing.assert_array_equal(counts(points, cuts), [0, 3, 0, 8.5, 0])
    with pytest.raises(ValueError):
        counts(points, [0, 2, 1])


def test_survival_splits_a_channel_at_nonelastic_support():
    # R(E)=E, S=1, sigma=2 barns up to E=4. The entrance interval [2,6]
    # contributes half covered and half outside, not a single midpoint factor.
    table = SimpleNamespace(energy_mev=[1, 10], range_g_cm2=[1, 10], stopping_mev_cm2_g=[1, 1])
    xs = SimpleNamespace(mt=3, discontinuities=(), energy_mev=[1, 4], sigma_barn=[2, 2])
    tables = SimpleNamespace(proton_al_range=table, al27_nonelastic_xs=xs)
    incoming = dict(edges=None, x=[1, 6], y=[1, 1])
    parts, kept = project(incoming, 1, np.array([1.0, 5.0]), np.array([4.0]), tables)
    np.testing.assert_array_equal(parts, [1, 0, 4, 0])
    np.testing.assert_allclose(kept, [2 + 2 * np.exp(-2 * AL_ATOMS_PER_GRAM_BARN)], rtol=1e-14)


def test_same_integral_does_not_hide_wrong_channel():
    with pytest.raises(ValueError, match="areas"):
        compare(np.array([2.0, 1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="zero"):
        compare(np.array([1e-30, 1.0]), np.array([0.0, 1.0]))


def test_sum_excludes_unattenuated_primary_and_double_counting(monkeypatch):
    monkeypatch.setattr(replay, "_metadata", lambda *_: None)

    def spectrum(value):
        return SimpleNamespace(
            x=(2.0,), bin_edges=(1.0, 3.0), ordinate_basis="bin_average", y=(value,)
        )

    components = SimpleNamespace(
        primary=spectrum(8), primary_survived=spectrum(5), secondary=spectrum(2), total=spectrum(7)
    )
    replay.verify_components(None, components, 1.0)
    for wrong in (5, 9, 10, 15):
        components.total = spectrum(wrong)
        with pytest.raises(AssertionError):
            replay.verify_components(None, components, 1.0)
