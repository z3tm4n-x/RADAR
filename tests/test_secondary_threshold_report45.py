"""Step 4.5: distinguish a threshold integral from a cut of a histogram."""

from math import sqrt

import pytest

from scripts import check_secondary_threshold_mission45 as threshold
from scripts.stage4_secondary_batch_operator import Row, exit_grid


def _case() -> tuple[Row, Row, Row, Row]:
    # The old 140..160 channel holds 20 particles. Only 4 are above 150,
    # and 6 more are in a distinct channel entirely above the threshold.
    meta = dict(
        orbit="LEO",
        mode="cumulative",
        level=4,
        unit="cm^-2",
        xy_sha256="paired",
        time_factor=1,
        in_response_domain=1.0,
    )
    old = dict(meta, edges_mev=(140, 160, 180, 200), counts=[20, 6, 0], density_per_mev=[1, 0.3, 0])
    fine = dict(
        meta,
        edges_mev=(140, 152, 160, 170, 180, 190, 200),
        counts=[18, 2, 5, 1, 0, 0],
        density_per_mev=[1.5, 0.25, 0.5, 0.1, 0, 0],
    )
    direct = dict(meta, edges_mev=(140, 150, 160, 180), counts=[16, 4, 6])
    split = dict(meta, edges_mev=(140, 145, 150, 155, 160, 170, 180), counts=[11, 5, 3, 1, 5, 1])
    return old, fine, direct, split


def test_direct_threshold_does_not_use_partial_bin_density() -> None:
    report = threshold._compare(*_case())
    assert report["status"] == "PASSED"
    assert report["direct"] == report["bisected"] == 10
    assert report["integral_percent"] == 0
    assert report["post81"] == 16
    assert report["post162"] == 11
    assert report["post81_percent"] == 60
    assert report["post162_percent"] == 10
    assert report["rebinned"] == [16, 4, 6]


@pytest.mark.parametrize(
    ("i", "key", "value", "message"),
    [
        (1, "unit", "cm^-2 s^-1", "Unpaired"),
        (2, "xy_sha256", "different", "Unpaired"),
        (3, "time_factor", 12, "Unpaired"),
        (2, "edges_mev", (140, 149, 160, 180), "nested"),
        (2, "counts", [15, 4, 6], "changed its total"),
        (3, "counts", [11, 5, 3, 1, 4, 2], "unchanged bin"),
        (0, "counts", [20, 6, 1], "empty upper tail"),
        (3, "counts", [11, 5, 5, -1, 5, 1], "Invalid threshold"),
    ],
)
def test_reject_inconsistent_threshold_run(i: int, key: str, value: object, message: str) -> None:
    rows = _case()
    rows[i][key] = value
    with pytest.raises(ValueError, match=message):
        threshold._compare(*rows)


def test_threshold_tolerance_is_strict_and_uses_bisected_result() -> None:
    old, fine, direct, split = _case()
    old.update(counts=[200, 6, 0], density_per_mev=[10, 0.3, 0])
    fine.update(counts=[180, 20, 5, 1, 0, 0], density_per_mev=[15, 2.5, 0.5, 0.1, 0, 0])
    direct["counts"] = [105, 95, 6]
    split["counts"] = [80, 26, 74, 20, 5, 1]
    report = threshold._compare(old, fine, direct, split)
    assert report["integral_percent"] == 1
    assert report["status"] == "FAILED"


def test_empty_threshold_interval_does_not_pass() -> None:
    rows = _case()
    for row in rows:
        row["counts"] = [0] * len(row["counts"])
        if "density_per_mev" in row:
            row["density_per_mev"] = row["counts"]
    result = threshold._compare(*rows)
    assert result["status"] == "UNSCORED"
    assert result["integral_percent"] is None


def test_threshold_layout_keeps_parent_and_covers_all_represented_births() -> None:
    direct, split, limit = threshold._layouts()
    _, original = exit_grid(False)
    assert direct == (original[35], 150.0, *original[36:39])
    assert direct[-2] < limit < direct[-1]
    assert split[::2] == direct
    assert split[1::2] == tuple(sqrt(a * b) for a, b in zip(direct, direct[1:]))
