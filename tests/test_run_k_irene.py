"""Check nested Mean turn sampling without calling an installed IRENE."""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pytest

from radar.erb.irene_io import IreneSamples
from radar.erb.irene_mission import mission_blocks
from scripts import run_k_irene as k

Array = NDArray[np.float64]


def _mean(
    p: Array, ap: tuple[float, ...], ae: tuple[float, ...], **opts: Any
) -> tuple[IreneSamples, IreneSamples]:
    assert opts["scenario"] is None
    assert (ap, ae) == tuple(k.GRIDS.values())

    def flux(grid: tuple[float, ...]) -> IreneSamples:
        # A nonconstant positive function on the absolute trajectory; overweigh
        # the very last samples to detect any accidental scaling of the tail.
        t = (p[:, 0] - k.EPOCH) * 86400
        y = 2 + np.sin(t / 10000) + 1e4 * (t > k.DURATION - 1000)
        values = y[:, None] * np.asarray(grid)
        return IreneSamples(values, np.ones(len(y)), np.zeros(len(y), bool), "a" * 64, "b" * 64)

    return flux(ap), flux(ae)


def test_nested_mean_equals_two_direct_mission_samples(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(k, "run_irene", _mean)
    report = k.report(tmp_path, 16)
    assert report["status"] == "INCOMPLETE" and report["normative_export_allowed"] is False
    assert report["sample_turns"] == [8, 16] and report["epoch_mjd"] == 61041
    assert report["duration_s"] == 315576000 and report["convergence"] == "not_certified"
    for name, orbit in k.ORBITS.items():
        case = report["orbits"][name]
        assert case["tail_rows"] > 0
        assert case["quadrature_weight_sum_s"] == pytest.approx([k.DURATION] * 2)
        assert len(set(case["sampled_turns_zero_based"])) == 16
        assert max(case["sampled_turns_zero_based"]) > 0.9 * case["complete_turns"]
        for size, field in ((8, "coarse_y"), (16, "y")):
            direct = {s: np.zeros(len(grid)) for s, grid in k.GRIDS.items()}
            for block in mission_blocks(orbit, k.EPOCH, k.DURATION, sample_turns=size):
                maps = _mean(block.positions, *k.GRIDS.values(), scenario=None)
                for s, data in zip(direct, maps, strict=True):
                    direct[s] += block.seconds @ data.flux
            for s, values in direct.items():
                spectrum = case["spectra"][s]
                assert spectrum["x"] == k.GRIDS[s]
                np.testing.assert_allclose(spectrum[field], values, rtol=1e-12)


def test_zero_reference_is_not_a_pass() -> None:
    sample = k._spectrum((1.0, 2.0, 4.0), np.array([0.0, 0.0, 1.0]), np.array([0.0, 2.0, 0.0]))
    assert sample["change_pct"] == [None, 100.0, None]
    assert sample["integral_per_cm2"] == 3.0
    assert sample["integral_change_pct"] == pytest.approx(200 / 3)


@pytest.mark.parametrize("count", (True, 1, 2, 6, 1024))
def test_no_accidental_full_run(count: int, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="power of two"):
        k.report(tmp_path, count)
