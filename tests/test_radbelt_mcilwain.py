"""The offline coordinate diagnostic must not require SpacePy for ordinary tests."""

import numpy as np
import pytest

from scripts import check_radbelt_mcilwain as probe


def test_mcilwain_sign_and_missing_data_before_ratio_clamping():
    coords = probe.map_coordinates(
        np.array([-1e31, np.nan, -2., 2., 0., 1., 1.]),
        np.array([4., 1., 31165.3, 31165.3, 1., 30000., -1e31]),
    )
    assert np.isnan(coords[[0, 1, 4, 6]]).all()
    np.testing.assert_allclose(coords[[2, 3]], [[2, 8], [2, 8]])
    assert 0 < coords[5, 1] < 1  # TRARA1, not the coordinate provider, floors b.


@pytest.mark.parametrize("peak_min", [False, True])
def test_state_specific_coverage_without_renormalization(peak_min):
    low = np.array([[8., 4.], [np.nan, np.nan], [0., 0.]])
    high = np.array([[np.nan, np.nan], [6., 12.], [np.nan, np.nan]])
    mean, peak = probe.reduce_pair(low, high, fraction=0.25, peak_min=peak_min)
    np.testing.assert_allclose(mean, [2.5, 2.])
    np.testing.assert_allclose(peak, [8, 4] if peak_min else [6, 12])
    assert probe.reduce_pair(low, high[:1].repeat(3, axis=0), fraction=1, peak_min=False) == (
        None, None,
    )
    with pytest.raises(ValueError):
        probe.reduce_pair(low, np.array([[0, np.nan]] * 3), fraction=.25, peak_min=peak_min)


def test_historical_pairing_and_common_sample_selection():
    tracks = {
        "native": np.array([[2., 1.], [np.nan, np.nan]]),
        "igrf": np.array([[2., 1.], [2., 1.]]),
        "jc60": np.array([[2., 1.], [2., 1.]]),
        "gsfc": np.array([[2., 1.], [np.nan, np.nan]]),
    }
    out = probe.compare(tracks, .25, 100.)
    assert out["all_coordinates_known"] == 1
    for model, fields in (("AP8", ["jc60", "gsfc"]), ("AE8", ["jc60", "jc60"])):
        p = out["spectra"][model + "_lm_historical"]
        assert p["field_min_max"] == fields
        assert p["common"] == out["spectra"][model + "_radar_v4"]["available"]
        mean = p["available"]["mean"]["band"]
        assert mean > p["common"]["mean"]["band"] > 0
        assert p["available"]["fluence"]["band"] == pytest.approx(mean * 100)
        assert p["available"]["peak"] == p["common"]["peak"]
    assert out["spectra"]["AE8_lm_historical"]["available"] == out["spectra"][
        "AE8_lm_igrf"
    ]["available"]
    assert out["spectra"]["AP8_lm_historical"]["available"]["mean"]["band"] < out["spectra"][
        "AP8_lm_igrf"
    ]["available"]["mean"]["band"]


def test_offline_integral_replay_preserves_rising_and_terminal_channels(monkeypatch):
    # 500 km / 98 deg, sample 676 (zero-based). This is not a monotone curve.
    # aep8 1.1.2, same Lm and B/B0, no conversion of geographic positions.
    coords = np.array([[1.1490325053297232, 1.0708667799682998], [np.nan, np.nan]])
    reference = np.array([[
        1.9916061007723993, 2.1940466692220983, 2.1250895128287524,
        2.0635489922106474, 1.7949398606851115, 1.7052286835170356,
        1.1660503819347883, 0., 0., 0., 0., 0., 0.,
    ]])

    def fixed(name, points, energies):
        assert name == "AP8MIN"  # Below AE8 floor; MAX uses separate, missing GSFC.
        np.testing.assert_array_equal(points, coords[:1])
        assert len(energies) == reference.shape[1]
        return reference

    monkeypatch.setattr(probe, "_aep8", fixed)
    tracks = {"jc60": coords, "gsfc": np.full_like(coords, np.nan)}
    out = probe.compare_integrals(tracks, .25)
    p = out["AP8"]
    check = p["checks"]["MIN"]
    assert check["retained"] == check["missing_trace"] == check["rising_pairs"] == 1
    assert check["support_disagreements"] == 0
    assert check["max_relative_positive"] < 1e-13
    assert p["checks"]["MAX"]["values_checked"] == 0
    assert out["AE8"]["mean_gt_cm2_s"] is None
    np.testing.assert_allclose(p["mean_gt_cm2_s"], .75 * reference[0] / 2, rtol=1e-13)
    channels = p["signed_mean_per_mev"]
    assert channels[0] < 0 < channels[6]  # 20-30 MeV has a zero upper integral.
    assert channels @ np.diff(p["thresholds_mev"]) == pytest.approx(p["band_cm2_s"])


def test_wrapper_limits_and_fortran_integer_guard():
    coords = np.array([[1., 1.], [1.199, 1.], [1.201, 1.], [11., 1.], [12., 1.], [13., 1.]])
    assert probe._in_domain("AP8", coords).tolist() == [True, True, True, True, False, False]
    assert probe._in_domain("AE8", coords).tolist() == [False, False, True, True, True, False]
    with pytest.raises(ValueError, match="integer range"):
        probe.compare_integrals({"jc60": np.array([[2., 1e12]])}, .5)
