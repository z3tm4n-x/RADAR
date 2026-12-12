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
