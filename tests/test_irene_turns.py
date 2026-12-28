"""Full mission comparisons without the private IRENE archive or executables."""

import numpy as np
import pytest

from scripts import check_irene_turns as study


@pytest.mark.parametrize("name", ["LEO", "HEO", "GEO"])
def test_design_keeps_a_representative_in_each_time_stratum(name):
    cfg, _, duration = study._setup(name)
    ids, dt, tail, weights = study.schedule(cfg.orbit, duration)
    period = study.model._period(cfg.orbit)
    n = int(duration // period)
    assert dt.sum() == pytest.approx(period)
    assert weights.sum() == pytest.approx(duration - n * period)
    assert tail[0] - weights[0] / 2 == pytest.approx(n * period)
    assert tail[-1] + weights[-1] / 2 == pytest.approx(duration)
    for pool in (ids, np.arange(259)):
        selected = study.select(cfg.orbit, pool, 128, True)
        ranks = pool.argsort().argsort()[selected]
        boundaries = np.arange(129) * len(pool) // 128
        assert np.all((boundaries[:-1] <= ranks) & (ranks < boundaries[1:]))
    chronological = study.select(cfg.orbit, ids, 128, False)
    np.testing.assert_array_equal(ids[chronological], np.sort(ids[:128]))


def test_gap_peak_and_tail_weights():
    # Two sampled turns stand for ten; the remainder is observed once.
    # Winners are at the trailing edge, leading edge and partial turn respectively.
    values = np.array([[[1.0, 1.0, 1.0], [6.0, 1.0, 1.0]], [[1.0, 7.0, 1.0], [1.0, 1.0, 1.0]]])
    total, peak, probes = study.reduce_turns(
        values,
        np.array([2.0, 8.0]),
        np.array([1, 8]),
        10.0,
        103.0,
        np.array([101.5]),
        np.array([3.0]),
        np.array([[1.0, 1.0, 9.0]]),
    )
    np.testing.assert_allclose(total, [303.0, 163.0, 127.0])
    np.testing.assert_array_equal(peak, [6.0, 7.0, 9.0])
    assert np.all(
        ((10 <= probes) & (probes <= 20))
        | ((80 <= probes) & (probes <= 90))
        | ((100 <= probes) & (probes < 103))
    )
    assert np.any(probes > 101.5)


@pytest.mark.parametrize("ids", [[1, 1], [1, 10], [-1, 8], [8, 1]])
def test_invalid_revolutions_do_not_count_toward_mission(ids):
    with pytest.raises(ValueError, match="turn index"):
        study.reduce_turns(
            np.ones((2, 2, 1)),
            np.array([2.0, 8.0]),
            np.array(ids),
            10.0,
            103.0,
            np.array([101.5]),
            np.array([3.0]),
            np.array([[1.0]]),
        )


def test_unequal_probe_sets_do_not_share_winners(monkeypatch):
    # Explicit disjoint samples, with the pulse in turn zero before any UTC
    # boundary. Neither the final partial turn nor the second design contains it.
    def designs(*args):
        return np.array([0, 5]), {(1, False): np.array([0]), (1, True): np.array([1])}

    monkeypatch.setattr(study, "designs_for", designs)

    def replay(name, orbit, epoch, ids):
        return {
            key: np.ones((len(ids), len(study.cell_widths(orbit)), len(axis)))
            for key, (_, axis) in study.SPECIES.items()
        }, "fixture"

    monkeypatch.setattr(study, "archived", replay)

    def fake(orbit, epoch, times):
        values = np.ones(len(times))
        values[times < 3600] = 100.0
        return {
            key: np.broadcast_to(values[:, None], (len(times), len(axis)))
            for key, (_, axis) in study.SPECIES.items()
        }

    monkeypatch.setattr(study, "query", fake)
    result = study.experiment("GEO")
    assert [case["spectra"]["proton"]["maximum_flux"][0] for case in result["cases"]] == [100, 1]


def test_native_trial_utc_probe_adds_no_fluence(monkeypatch):
    calls = []

    def fake(orbit, epoch, times):
        assert np.all(np.diff(times) > 0)
        calls.append(times)
        return {
            key: np.broadcast_to(
                np.where(times[:, None] == 86400.5, 10.0, 1.0), (len(times), len(grid))
            )
            for key, (_, grid) in study.SPECIES.items()
        }

    monkeypatch.setattr(study, "query", fake)
    result = study.experiment("GEO", fresh=True)
    (case,) = result["cases"]
    assert case["rows"] == len(calls[0]) and case["probes"] == len(calls[1])
    assert not result["normative_export_allowed"]
    for spectrum in case["spectra"].values():
        np.testing.assert_allclose(spectrum["mission_fluence"], result["seconds"])
        np.testing.assert_allclose(spectrum["maximum_flux"], 10.0)
