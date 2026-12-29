import math

import numpy as np
import pytest

from scripts.compare_spectra410 import GEO, combined_let, l_cases, let_low_band, proposals, triangle
from scripts.run_all_k410 import columns
from scripts.spectral_metrics410 import Curve, compare


def test_comparison_support_partial_bin_and_point_power_law():
    bin_curve = Curve.read(dict(edges=[0, 2, 5], x=[1, 3], y=[1, 2]))
    points = Curve.read(dict(x=[1, 4], y=[2, 0.5]))
    s, b, pairs = compare(bin_curve, points, [0.5, 1, 2, 3, 5])
    assert [t["threshold"] for t in b] == [None, 1, 2, 3]
    assert b[0]["radar"] == 5
    assert b[0]["reference"] == pytest.approx(2 * math.log(4))
    assert b[-1]["reference"] == pytest.approx(2 * math.log(4 / 3))
    assert b[0]["linear_ratio"] == pytest.approx(5 / 3.75)
    assert s["positive"] == 2
    assert list(pairs)[1] == pytest.approx((2, 4, 2, math.log(2)))


def test_asymmetric_zeros_gaps_and_out_of_support():
    p = Curve.read(dict(x=[1, 2, 3], y=[0, 1, 0]))
    q = Curve.read(dict(x=[1, 2, 3], y=[1, 0, 0]))
    s, b, _ = compare(p, q, [2])
    assert (s["both_zero"], s["radar_zero"], s["ref_zero"], s["positive"]) == (1, 1, 1, 0)
    assert b[1]["ratio"] is None
    assert b[0]["ratio"] == pytest.approx(2)
    bins = Curve.read(dict(x=[1.5, 2.5], edges=[1, 2, 3], y=[0, 1], unavailable=[0]))
    s, b, _ = compare(bins, p, [2])
    assert s["n"] == 1 and b[0]["gaps"] and b[0]["ratio"] is None and b[1]["ratio"] == 2
    assert compare(q, Curve.read(dict(x=[3, 4], y=[1, 2])), []) is None


@pytest.mark.parametrize("x,y", [([1, 1], [1, 2]), ([1, 2], [1, -2]), ([1, 2], [1, math.nan])])
def test_bad_axes_and_densities_rejected(x, y):
    with pytest.raises(ValueError):
        Curve.read(dict(x=x, y=y))


def test_added_let_conserves_each_population():
    info = dict(run="a", source="sep", depth=1, mode="peak", x_unit="L", y_unit="Y")
    h = dict(info, x=[1, 4], y=[3, 2], edges=[0, 2, 6])
    p = dict(info, x=[1.5, 2.5], y=[1, 2], edges=[1, 2, 3])
    out = combined_let(h, p)
    assert out["y"] == [3, 4, 4, 2]
    assert np.dot(np.diff(out["edges"]), out["y"]) == 17
    with pytest.raises(ValueError):
        combined_let(h, dict(p, mode="fluence"))


def test_let_low_fraction_uses_reference_support_once():
    ref = dict(id="Л.3.2.4", kind="hze_let", source="gcr", column=0, depth=.01, mode="peak",
               x=[.002, .010], y=[1., 1.])
    row, = let_low_band("ost", [ref, dict(ref, kind="proton_let")])
    for key in ("fraction", "linear_fraction"):
        assert row[key] == pytest.approx((.00630 - .002) / .008, abs=1e-14)
    with pytest.raises(ValueError):
        list(let_low_band("ost", [dict(ref, x=[.1, 1.])]))


def test_durations_are_not_interchangeable():
    a, b = proposals(dict(run="capture_K46_02_HEO_P010", mode="daily"))
    assert a[1:] == ("peak", "orbital_vs_peak", 1, 1 / 86400)
    assert b[1:] == ("fluence", "orbital_vs_mean", 1 / 3652.5, 1)
    assert l_cases("Л.4.10") == ["LEO7000_60"]
    assert len(l_cases("Л.3.2.1")) == 2
    assert len(list(columns(True))) == len(list(columns(False))) == 46
    assert list(columns(True))[19][2].inclination_deg == 98
    assert list(columns(False))[2][2].perigee_altitude_km == 700
    assert list(columns(False))[39][2].apogee_altitude_km == 250000


def test_triangle_same_bounds_and_scaling_for_all_three_integrals():
    shared = dict(run=GEO, kind="hze_let", depth=0.01, source="gcr", model_mode="peak")
    cos = dict(shared, origin="cosrad", ref="gl_x.txt", test="orbital_vs_peak",
               model_scale=1, ref_scale=1 / 86400)
    ost = dict(shared, origin="ost", ref="Л.3.2.4", native="peak")
    model = dict(x=[0.1, 5], y=[2, 2])
    archive = dict(x=[0.2, 4], y=[86400, 86400])
    standard = dict(x=[0.01, 2], y=[4, 4])
    t = list(triangle([cos, ost], [(model, archive), (model, standard)]))
    assert (t[0]["lo"], t[0]["hi"]) == (0.2, 2)
    assert t[-1]["threshold"] == 1
    assert t[-1]["radar_cosrad"] == pytest.approx(2)
    assert t[-1]["radar_ost"] == pytest.approx(0.5)
    assert t[-1]["cosrad_ost"] == pytest.approx(0.25)
