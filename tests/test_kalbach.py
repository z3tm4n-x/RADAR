"""ENDF-6 MF6 LAW=1 LANG=2: angular tests independent of aluminium transport."""

from dataclasses import replace
from importlib import resources
from itertools import groupby
from math import fsum, sqrt, tanh

import numpy as np
import pytest

from radar.nuclear.kalbach import KalbachMann, proton_al27_lab_classical, proton_al27_slope
from radar.nuclear.tendl import TendlMf6ProtonPdfPoint, parse_mf6_secondary_proton_points


@pytest.mark.parametrize(
    ("e", "ep", "expected"),
    [
        # Hand substitution into NJOY2016 acecm/bachaa for ZA 1001, 1001, 13027;
        # NJOY uses rounded powers 0.333333333 / 0.666666667 / 1.33333333.
        (10.0, 0.5, 0.3127189629129457),
        (60.0, 25.0, 1.518724027082578),
        (200.0, 180.0, 10.307472251678897),
    ],
)
def test_both_slope_breaks(e: float, ep: float, expected: float) -> None:
    assert proton_al27_slope(e, ep) == pytest.approx(expected, abs=5.0e-9, rel=0)


def test_tabulated_slope_and_missing_parameters_are_distinct() -> None:
    point = TendlMf6ProtonPdfPoint(
        5, 1, 100.0, 20.0, 0.4, reference_frame_lct=3, angular_lang=2, angular_parameters=(0.8, 0.0)
    )
    law = KalbachMann.from_proton_al27(point)
    assert law.slope == 0 and law.density(-1) == law.density(1) == 0.5
    with pytest.raises(ValueError, match="NA="):
        KalbachMann.from_proton_al27(replace(point, angular_parameters=()))
    for bad in (
        replace(point, angular_lang=1),
        replace(point, discrete=True),
        replace(point, reference_frame_lct=1),
    ):
        with pytest.raises(ValueError, match="continuous CM"):
            KalbachMann.from_proton_al27(bad)
    with pytest.raises(ValueError, match="cosine"):
        law.density(1.01)
    assert KalbachMann(1.0, 1000.0).density(-1.0) == 0.0
    assert KalbachMann(1.0, 1000.0).density(1.0) == 1000.0


def test_all_tendl_proton_cm_knots_and_energy_histograms() -> None:
    bundle = resources.files("radar.data.normative").joinpath("tendl/p-Al027.tendl.txt")
    with resources.as_file(bundle) as path:
        _, points = parse_mf6_secondary_proton_points(path)
    assert len(points) == 4972
    assert {p.mt for p in points} == {5, 28, 41, 44, 45, 103, 111, 112, 115, 116}
    assert {
        (p.reference_frame_lct, p.angular_lang, len(p.angular_parameters), p.discrete)
        for p in points
    } == {(3, 2, 1, False)}
    laws = [KalbachMann.from_proton_al27(p) for p in points]
    assert fsum(a.precompound_fraction for a in laws) == pytest.approx(
        1886.06710042926, rel=1.0e-13
    )
    for n in (16, 32):
        mu, w = np.polynomial.legendre.leggauss(n)
        f = np.array([[a.density(float(x)) for x in mu] for a in laws])
        assert np.min(f) >= 0.0
        np.testing.assert_allclose(f @ w, 1, rtol=0, atol=5.0e-14)
        # Reversed CM axis would preserve normalization but invert this moment.
        expected = [a.precompound_fraction * (1 / tanh(a.slope) - 1 / a.slope) for a in laws]
        np.testing.assert_allclose(f @ (mu * w), expected, rtol=0, atol=5.0e-14)

    areas = []
    for _, group in groupby(points, key=lambda p: (p.mt, p.product_index, p.incident_energy_mev)):
        knots = list(group)
        areas.append(
            fsum(
                (b.emitted_energy_mev - a.emitted_energy_mev) * a.pdf_per_mev
                for a, b in zip(knots, knots[1:])
            )
        )
    assert len(areas) == 106
    np.testing.assert_allclose(areas, 1, rtol=0, atol=2.0e-6)

    # Independent expanded formula. Test the longitudinal component rather
    # than dividing by an almost zero energy for backward emission.
    ratio = 26.74975 / 0.9991673
    for point in points:
        e, ep = point.incident_energy_mev, point.emitted_energy_mev
        for u in (-1.0, -0.5, 0.0, 0.5, 1.0):
            energy, cosine = proton_al27_lab_classical(e, ep, u)
            expected_e = ep + e / (1 + ratio) ** 2 + 2 * u * sqrt(e * ep) / (1 + ratio)
            assert abs(energy - expected_e) < 1.0e-12
            assert cosine is not None and -1 <= cosine <= 1
            assert abs(sqrt(energy) * cosine - (sqrt(ep) * u + sqrt(e) / (1 + ratio))) < 1.0e-13


def test_classical_lab_direction_and_stationary_limit() -> None:
    q = 0.9991673 / (26.74975 + 0.9991673)
    assert proton_al27_lab_classical(1.0, q * q, -1.0) == (0.0, None)
    assert proton_al27_lab_classical(1.0, 0.0, -1.0) == (q * q, 1.0)
    assert proton_al27_lab_classical(100.0, 10.0, -1.0) == pytest.approx((7.85234346422753, -1.0))
    assert proton_al27_lab_classical(100.0, 10.0, 1.0) == pytest.approx((12.406963592142585, 1.0))
    with pytest.raises(ValueError):
        proton_al27_lab_classical(201.0, 0.0, 0.0)
