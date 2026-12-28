"""Polar timing experiments must not change the standard IRENE setup."""

from dataclasses import replace
from math import floor

import numpy as np
import pytest

from radar.erb import irene, irene_fast
from radar.erb.irene_io import IreneSamples
from scripts import check_irene_workers410 as bench
from scripts import check_polar410 as polar
from scripts.stage410_plan import Case

SECONDS = 5 * 31557600


@pytest.mark.parametrize("name", polar.POLAR)
def test_polar_sampling_keeps_turn_boundaries_and_tail(name):
    orbit = Case(name, "9", "peak").expected().orbit
    sample = polar.polar_sample(orbit, SECONDS, group=1)
    period = irene._period(orbit)
    complete = floor(SECONDS / period)
    assert len(sample.ids) == 512
    assert np.all(np.diff(sample.ids) > 0)
    assert 0 <= sample.ids[0] < sample.ids[-1] < complete
    turns = np.floor(sample.times / period).astype(int)
    unique, first = np.unique(turns, return_index=True)
    np.testing.assert_array_equal(unique, np.r_[sample.ids, complete])
    weights = sample.weights.copy()
    weights[turns < complete] *= len(sample.ids) / complete
    assert np.max(weights) <= 30 + 1e-9
    start, end = sample.times - weights / 2, sample.times + weights / 2
    np.testing.assert_allclose(start[first], unique * period, rtol=0, atol=1e-7)
    last = np.r_[first[1:] - 1, len(turns) - 1]
    np.testing.assert_allclose(
        end[last], np.r_[(unique[:-1] + 1) * period, SECONDS], rtol=0, atol=1e-7
    )
    same = turns[1:] == turns[:-1]
    np.testing.assert_allclose(start[1:][same], end[:-1][same], rtol=0, atol=1e-7)
    assert sample.weights.sum() == pytest.approx(SECONDS, rel=1e-13)


def test_polar_not_a_replacement_for_other_grids():
    for name in ("LEO", "HEO", "GEO"):
        with pytest.raises(ValueError, match="polar"):
            polar.polar_sample(Case(name, "9", "peak").expected().orbit, SECONDS, group=1)
    with pytest.raises(ValueError, match="grouping"):
        polar.polar_sample(Case("PO450", "9", "peak").expected().orbit, SECONDS, group=2)


def test_trial_checks_both_modes_restores_factory_and_counts_probes(monkeypatch):
    cfg = replace(Case("PO450", "9", "peak").expected(), irene_fast_group=1)
    original = irene_fast.representative_turns

    def run(positions, proton, electron, **kwargs):
        n = len(positions)
        return tuple(
            IreneSamples(
                np.full((n, len(axis)), value), np.ones(n), np.zeros(n, bool), "a" * 64, "b" * 64
            )
            for axis, value in ((proton, 2.0), (electron, 3.0))
        )

    monkeypatch.setattr(irene, "run_irene", run)
    products, meta = polar.trial(cfg)
    assert irene_fast.representative_turns is original
    assert meta["irene_turn_selection"] == polar.METHOD
    assert len(products) == 4
    for species, value in (("proton", 2.0), ("electron", 3.0)):
        np.testing.assert_allclose(products[species + " mission_fluence"].y, SECONDS * value)
        peak = products[species + " maximum_flux"]
        np.testing.assert_allclose(peak.y, value)
        assert int(dict(peak.transformation_chain[-1].parameters)["irene_peak_extra_samples"]) > 0


def test_benchmark_rejects_mismatched_results(monkeypatch):
    monkeypatch.setattr(bench, "ordered_pairs", lambda f, it, w: [w])
    with pytest.raises(ValueError, match="Unequal"):
        bench.benchmark([1])
