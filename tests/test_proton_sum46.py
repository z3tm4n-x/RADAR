"""Small independent controls of item 9, no retained mission files required."""

import pytest

from scripts.check_proton_sum46 import compare_counts, project_counts


def test_common_proton_window_only_counts_in_band_particles() -> None:
    edges = (1.0, 2.0, 4.0, 5.0)
    # Densities 4 and 2, not counts 8 and 6 on each shorter interval.
    source = project_counts((0.0, 2.0, 5.0), (8.0, 6.0), edges)
    other = project_counts((1.0, 4.0, 6.0), (3.0, 8.0), edges)
    assert source == (4.0, 4.0, 2.0)
    assert other == (1.0, 2.0, 4.0)
    assert sum(source) + sum(other) == 17


@pytest.mark.parametrize("edges", [(0.0, 4.0), (1.0, 3.0), (1.0, 2.0, 5.0), (2.0, 2.0)])
def test_no_extrapolation_or_crossing_native_bins(edges: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        project_counts((1.0, 2.0, 4.0), (1.0, 1.0), edges)


def test_refined_denominator_strict_cut_and_zero_policy() -> None:
    result = compare_counts(
        (99.0, 0.0, 1.0, 0.0), (100.0, 0.0, 0.0, 1.0), (1.0, 2.0, 3.0, 4.0, 5.0)
    )
    assert result["total"]["status"] == "PASSED"
    assert result["total"]["percent"] == pytest.approx(100 / 101)
    assert result["both_zero"] == 1
    assert [r["percent"] for r in result["exceptions"]] == [1.0, None, 100.0]
    assert result["exceptions"][1]["low"] == 3.0
    assert result["exceptions"][1]["absolute"] == 1.0
    zero = compare_counts((0.0,), (0.0,), (1.0, 2.0))
    assert zero["total"]["status"] == "UNSCORED"
    assert zero["worst_bin_pct"] is None
