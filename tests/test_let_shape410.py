"""Synthetic checks of the archived-input diagnostic, not model reference values."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.check_let_independent410 import preimages
from scripts.check_let_shape410 import areas, distance, energy_shape, orbit, replay
from scripts.spectral_metrics410 import Curve


def test_normalized_shape_keeps_zeros_and_is_invariant_to_scale():
    a = np.array([3., 1., 0.])
    assert distance(a, 1000 * a) == 0
    assert distance(a, np.array([0., 1., 3.])) == .75
    assert distance(a, np.zeros(3)) is None
    assert distance(np.zeros(3), np.zeros(3)) is None


def test_energy_match_is_clipped_and_not_scaled_to_force_a_fit():
    a = Curve.read(dict(x=[1., 1.5, 3.], y=[5., 5., 5.]))
    b = Curve.read(dict(x=[1., 2., 4.], y=[1., 1., 1.]))
    stats = energy_shape(a, b)
    assert stats["hi"] == 3. and stats["ratio"] == pytest.approx(5.)
    assert stats["distance"] == pytest.approx(0.)


def test_unequal_widths_are_integrated_before_normalization():
    c = Curve.read(dict(x=[1.5, 3.5], edges=[1., 2., 5.], y=[3., 1.]))
    assert areas(c, np.array([1., 2., 5.])).tolist() == [3., 3.]
    assert areas(c, np.array([1., 3., 4.])).tolist() == [4., 1.]
    with pytest.raises(ValueError, match="Extrapolation"):
        areas(c, np.array([.5, 5.]))


def test_inverse_images_keep_both_branches_and_clip_energy():
    # 1/E, twice in bin 1 and once in bin 0; intersect both support limits.
    curve = Curve.read(dict(x=[1., 2., 8.], y=[1., .5, .125]))
    spans = (np.array([.5, 2., 4., 10.]), np.array([1, 0, 1]))
    v = replay(curve, spans, 6., 2, True)
    np.testing.assert_allclose(v, np.log([2., 3.]))
    assert replay(curve, spans, .25, 2, True).tolist() == [0., 0.]
    assert replay(curve, spans, 10., 2, False).sum() == pytest.approx(.75 + .3125 * 6)


def test_cut_applies_to_residual_energy_not_to_incident():
    # R'(E)=1 so an exit cut at 1 requires E >= 3 behind 2 g/cm².
    rows = [SimpleNamespace(material_z=z, energy_mev_per_nucleon=e, mass_parameter_u=4.,
                            stopping_electronic_mev_cm2_g=loss, stopping_nuclear_mev_cm2_g=0.,
                            stopping_radiative_mev_cm2_g=0.)
            for e in (.1, 1., 2., 6.) for z, loss in ((13, 4.), (14, 1500.))]
    spans = preimages(rows, None, [2.], [0., 1., 2.], min_exit=1.)
    curve = Curve.read(dict(x=[1., 6.], y=[1., 1.]))
    np.testing.assert_allclose(replay(curve, spans[2.], 6., 2, False), [0., 3.])


def test_archive_units_model_zeros_and_complete_roster():
    rows = [dict(source="sep", kind="ion", depth=None, z=z, mode="daily",
                 x=[1., 10.], y=[0. if 3 <= z <= 5 else 86400.] * 2,
                 y_unit="1/((MeV/nucleon)*cm2*day)") for z in range(2, 29)]
    result = orbit(rows, "sep", "daily", True)
    assert len(result) == 24 and result[2].y.tolist() == [1., 1.]
    with pytest.raises(ValueError):
        orbit(rows[:-1], "sep", "daily", True)
    rows[1]["y"] = [1., 1.]
    with pytest.raises(ValueError):
        orbit(rows, "sep", "daily", True)
