from pathlib import Path

import pytest

from scripts import diagnose_cosrad410 as diag
from scripts.read_cosrad410 import ARCHIVE


def test_let_first_moment_is_invariant_to_differential_units() -> None:
    # f(L) = 2 per MeV cm2/mg, integral L*f(L) from 1 to 3 is 8.
    mg = diag._moment([1, 1.5, 3], [2, 2, 2])
    g = diag._moment([1000, 1500, 3000], [0.002, 0.002, 0.002])
    assert mg == 8 and mg * 1.602176634e-5 == pytest.approx(g * 1.602176634e-8)
    with pytest.raises(ValueError):
        diag._moment([1, 1], [1, 2])


def test_compare_per_day_with_per_second_and_mission() -> None:
    rows = [
        dict(run="a", source="sep", kind="proton", mode=mode, z=None, x=[1, 2, 3, 4], y=y)
        for mode, y in (
            ("daily", [86400, 1, 0, 0]),
            ("peak", [1, 1, 0, 1]),
            ("fluence", [3652.5, 3652.5, 0, 0]),
        )
    ]
    result = diag._time(rows)["sep:proton"]
    assert result["mixed_zero"] == result["all_zero"] == 1
    assert result["nearer_peak"] == result["nearer_mean"] == 1
    assert result["daily_over_peak"]["max"] == result["daily_over_mean"]["min"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        diag._time(rows + rows)
    with pytest.raises(ValueError, match="Unpaired"):
        diag._time(rows[:2])


def test_real_k46_replay() -> None:
    archives = Path(__file__).resolve().parents[1] / "outputs"
    if not (archives / ARCHIVE).exists() and archives.parent.parent.name == "outputs":
        archives = archives.parent.parent
    if not (archives / ARCHIVE / next(iter(diag.PINS))).exists():
        pytest.skip("Optional private K46 captures are not installed")
    result = diag.diagnose(archives)
    assert len(result["dose_rows"]) == 5 * 9 * 3
    ratios = result["dose_ratios"]
    assert ratios["erb"]["over_charged"]["n"] == 36
    assert ratios["gcr"]["over_charged"]["n"] == ratios["sep"]["over_charged"]["n"] == 45
    assert ratios["gcr"]["over_charged"]["median"] == pytest.approx(0.9990452, abs=1e-6)
    assert ratios["sep"]["over_ion"]["median"] > 15
    assert result["time_all"]["erb:proton"]["nearer_mean"] == 165
    assert result["time_all"]["sep:proton"]["nearer_peak"] == 206
