"""Synthetic checks of 4.10.1 reduction; no external field or map resources required."""

from pathlib import Path

import numpy as np
import pytest

from radar.local_cache import CacheEntry
from scripts.check_map_reduction410 import Reduction, cache_only, compare


def test_keep_time_of_missing_rows_and_exclude_probes_from_mean():
    r = Reduction()
    w = np.array([0.25, 0.75])
    edges = (1.0, 3.0, 4.0)
    for name in ("AP8MIN", "AP8MAX"):
        r.begin(name, edges, w)
    r.accumulate("AP8MIN", [0], np.array([[12.0, 4.0, 1.0]]), w)
    r.accumulate("AP8MAX", [1], np.array([[11.0, 13.0, 3.0]]), w)
    r.begin("AP8MIN", edges, None)
    r.accumulate("AP8MIN", [0], np.array([[23.0, 3.0, 1.0]]), None)
    products = r.products("proton")
    np.testing.assert_array_equal(products["maximum_flux"], [10, 3])
    avg = 0.337188434696
    np.testing.assert_allclose(
        products["mission_fluence"],
        np.array([(1 - avg) * 1 - 0.75 * avg, (1 - avg) * 0.75 + 7.5 * avg]) * 157788000,
        rtol=1e-11,
    )


def test_wrong_state_is_not_a_peak_and_zero_is_strict():
    r = Reduction()
    for name, value in (("AE8MIN", 10.0), ("AE8MAX", 4.0)):
        r.begin(name, (1.0, 2.0), np.ones(1))
        r.accumulate(name, [0], np.array([[value, 0.0]]), np.ones(1))
    assert r.products("electron")["maximum_flux"].tolist() == [4.0]
    with pytest.raises(ValueError, match="zero"):
        compare(np.zeros(1), [1e-30])


def test_replay_never_stores_or_fills_a_cache_miss(tmp_path: Path):
    item = CacheEntry(tmp_path / "absent", b"key")
    with cache_only(tmp_path, tmp_path):
        with pytest.raises(FileNotFoundError):
            item.load(2)
        with pytest.raises(AssertionError):
            item.store(b"xx")
    assert not item.path.exists()
