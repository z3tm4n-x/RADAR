"""Guards on the experimental AP8MIN substitution, not on production AP8."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig
from radar.erb import mcilwain as ap8
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irbem import Track
from scripts import compare_kn2012 as kn
from scripts.compare_kn2012 import EDGES, FIRST, STOP, WIDTHS, _spectrum, substitute_min


def test_only_fully_supported_minimum_cells_are_replaced() -> None:
    shells = np.array([1.139, 1.14, 1.4, 1.401, 1.5, np.nan, 1.2, 1.2, 1.2, 1.2])
    ratios = np.array([1, 1, 1, 1, 1, 1, 0.999, np.nan, 1, 10])
    original = np.full((len(shells), len(WIDTHS)), 42.0)
    original[8] = -np.inf  # The AP8 field did not trace this point.
    original[0, 0] = -1.0  # Do not silently clamp an inversion.
    saved = original.copy()
    trial, mask = substitute_min(original, shells, ratios)
    np.testing.assert_array_equal(original, saved)
    np.testing.assert_array_equal(np.flatnonzero(mask), [1, 2, 9])
    np.testing.assert_array_equal(trial[~mask], original[~mask])
    assert FIRST == 0 and EDGES[STOP] < 140 < EDGES[STOP + 1]
    np.testing.assert_array_equal(trial[:, STOP:], original[:, STOP:])
    assert np.all(trial[1:3, :STOP] > 0) and np.all(trial[9, :STOP] == 0)


def test_invalid_shapes_and_unavailable_spectra_are_not_reported_as_zeros() -> None:
    with pytest.raises(ValueError):
        substitute_min(np.zeros((1, len(WIDTHS))), np.ones((1, 1)), np.ones((1, 1)))
    for bad in (-1, -np.inf, np.nan):
        with pytest.raises(ValueError):
            _spectrum(np.full(len(WIDTHS), bad))
    assert _spectrum(np.ones(len(WIDTHS)))["integral"] == pytest.approx(EDGES[-1] - EDGES[0])


def test_peak_probes_have_no_time_weight_and_max_is_shared(monkeypatch: pytest.MonkeyPatch) -> None:
    config = CalculationConfig(mission=MissionConfig(2026, 5), orbit=OrbitConfig.circular(400, 51.6))
    track = Track("JC60", np.array([1.2, 1.2, 1.2, np.nan]), np.ones(4), 0)
    monkeypatch.setattr(ap8, "engineering_grid", Mock(return_value=(1, 1)))
    monkeypatch.setattr(kn, "historical_tracks", Mock(return_value=(track, track)))
    monkeypatch.setattr(kn, "historical_peak_track", Mock(return_value=track))
    monkeypatch.setattr(kn, "load_ae8_ap8_radbelt_maps", Mock(return_value={"AP8MIN": 1, "AP8MAX": 2}))
    maximum = SimpleNamespace(valid=np.ones(4, bool), count=4, mean_gt=8 * (EDGES[-1] - np.array(EDGES)))
    monkeypatch.setattr(ap8, "_evaluate_map", Mock(return_value=maximum))
    monkeypatch.setattr(kn, "_ost_erb_solar_max_fraction", Mock(return_value=0.25))
    rows = np.repeat([[2., 4.], [2., 4.], [2., 4.], [-np.inf, -np.inf]], len(WIDTHS), axis=1)
    probes = np.repeat([[50., 60.]], len(WIDTHS), axis=1)
    monkeypatch.setattr(kn, "_paired_min", Mock(side_effect=[
        (rows, np.array([True, True, True, False])), (probes, np.array([True])),
    ]))
    monkeypatch.setattr(kn, "probe_periodic_peaks", lambda g, n, r, evaluate: evaluate([(0., 0.)]))
    result = kn.compare(config)
    assert result["ap8min_untraced_time_fraction"] == 0.25
    for name, low, peak in (("ap8", 2., 50.), ("trial", 4., 60.)):
        flux, fluence = result["maximum_flux_cm2_s_mev"], result["mission_fluence_cm2_mev"]
        assert isinstance(flux, dict) and isinstance(fluence, dict)
        np.testing.assert_allclose(flux[name]["density"], peak)
        mean = (1 - 0.25) * (3 * low / 4) + 0.25 * 8
        np.testing.assert_allclose(fluence[name]["density"], mean * 5 * ERB_SECONDS_PER_YEAR)
