"""Synthetic tests: no COSRAD files, Fortran or external packages required."""

from io import BytesIO

import numpy as np
import pytest

from scripts import check_cosrad_erb_tables as probe


@pytest.mark.parametrize("particle", ["P", "E"])
def test_sorted_geographic_tables_and_invalid_input(particle):
    heights = probe.HEIGHTS[int(particle == "E") :]
    nodes = [(h, b) for h in heights for b in probe.LATITUDES]
    rows = np.ones((len(nodes), 2 + len(probe.GRID[particle])))
    rows[:, :2] = nodes
    rows[:, 2] = np.arange(len(nodes))

    def encode(data):
        out = BytesIO()
        np.savetxt(out, data, fmt="%g")
        return out.getvalue()

    ordered = probe.read_table(encode(rows[::-1]), particle)
    np.testing.assert_array_equal(ordered[:, :, 0].ravel(), np.arange(len(nodes)))
    for bad in (rows[:-1], rows[:, :-1], np.vstack([rows[1], rows[1:]])):
        with pytest.raises(ValueError):
            probe.read_table(encode(bad), particle)
    for value in (np.nan, -1.0, np.inf):
        rows[0, -1] = value
        with pytest.raises(ValueError):
            probe.read_table(encode(rows), particle)


def test_missing_table_is_not_a_zero_spectrum(tmp_path):
    with pytest.raises(ValueError, match="TAB_PI.DAT"):
        probe.read_reference(tmp_path)


def test_mean_and_peak_are_not_interchangeable():
    points = np.zeros((1, 1, 60, 2))
    points[0, 0, 0, 0] = 61.0
    points[0, 0, 30, 1] = 122.0
    result = probe.reduce_longitude(points)
    np.testing.assert_allclose(result["mean60"][0, 0], np.array([61.0, 122.0]) / 60)
    np.testing.assert_allclose(result["mean61_0"][0, 0], [2.0, 2.0])
    np.testing.assert_allclose(result["mean61_180"][0, 0], [1.0, 4.0])
    np.testing.assert_allclose(result["peak"][0, 0], [61.0, 122.0])


def test_missed_and_extra_cells_not_hidden_by_zeros():
    q = probe.metrics(np.array([0.0, 0.0, 1.0, 5.0]), np.array([0.0, 1.0, 1.0, 0.0]))
    assert q["positive"] == 2 and q["within_1pct"] == 1
    assert q["median_abs_percent"] == 50 and q["l1_percent"] == 300
    assert q["missed"] == q["extra"] == q["both_zero"] == 1
    z = probe.metrics(np.zeros(4), np.zeros(4))
    assert z["median_abs_percent"] is None and z["l1_percent"] is None
    with pytest.raises(ValueError):
        probe.metrics(np.array([np.nan]), np.ones(1))


def test_legacy_difference_is_explicit_and_propagates_missing():
    a = probe.diagnostic_bin(
        np.array([8.0, 2.0, 4.0, np.nan]), np.array([2.0, 8.0, 0.0, np.nan]), np.full(4, 2.0)
    )
    np.testing.assert_allclose(a, [3.0, 3.0, 0.0, np.nan])


@pytest.mark.parametrize(
    "particle,lowest,highest,count", [("P", 0.1, 300.0, 34), ("E", 0.05, 7.0, 21)]
)
def test_comparison_respects_domain_and_shared_longitude_coverage(
    monkeypatch,
    particle,
    lowest,
    highest,
    count,
):
    monkeypatch.setattr(probe, "HEIGHTS", (200, 400, 2000, 40000))
    monkeypatch.setattr(probe, "LATITUDES", (0,))
    monkeypatch.setattr(probe, "LONGITUDES", (0, 180))

    class Linear:
        descriptor = (0, 0, 0, 0, 0, 2048)

        def log_integral_flux_gt_e(self, *, l_shell, b_over_b0, energies_mev):
            assert lowest <= min(energies_mev) < max(energies_mev) <= highest
            return np.log10(1000 - np.array(energies_mev))

    first = np.tile([2.0, 1.0], (8, 1))
    other = first.copy()
    other[2] = np.nan
    other[7] = [14.0, 1.0]
    common = probe.common_rings(Linear(), [first, other], particle)
    dims = (4 - int(particle == "E"), 1, len(probe.GRID[particle]))
    ref = np.ones(dims)
    case, paired = probe.assess(Linear(), first, particle, ref, ref * 2, common)
    assert paired["peak"][0].shape == (dims[0] - 2, count)
    assert case["complete_rings"] == dims[0]
    assert case["compared_rings"] == dims[0] - 2
    assert len(case["forward_labels_mev"]) == count
    for op, stats in case["forward"].items():
        assert stats["excluded_geography_positive"] == 2 * count
        assert stats["complete"]["positive"] == (dims[0] - 2) * count
        expected = 50 if op == "peak" else 0
        assert stats["complete"]["median_abs_percent"] == pytest.approx(expected, abs=1e-7)
        assert not stats["above_25000"]["positive"]
    assert {v["peak"]["positive"] for v in case["energy_tests"].values()} == {
        (dims[0] - 2) * (count - 1)
    }


def test_phase_order_ignores_equal_printed_cells():
    low = np.array([4.0, 7.0, 8.0, 1.0]), np.array([2.0, 4.0, 3.0, 1.0])
    high = np.array([3.0, 8.0, 8.0, 0.0]), np.array([1.0, 3.0, 4.0, 1.0])
    assert probe.phase_order(low, high) == {
        "distinct": 3,
        "same_order": 1,
        "opposite": 1,
        "tied_model": 1,
    }
