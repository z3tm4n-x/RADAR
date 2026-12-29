"""Numerical checks for the time-grid experiment, no local mission files."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationSource, SpectrumQuantity
from radar.core.units import Unit
from radar.erb.irene_io import IreneSamples
from radar.erb.irene_mission import mission_blocks
from radar.report_io import write_new_json_report
from scripts import check_irene_grid as check
from scripts import sample_irene_grid as sample


@pytest.mark.parametrize("name", ["LEO", "GEO", "HEO"])
def test_parent_grid_reproduces_native_cells_and_turn_boundaries(name):
    cfg, epoch, _ = sample._setup(name)
    period = sample.model._period(cfg.orbit)
    duration = period * 2 + 3.75
    (expected,) = mission_blocks(cfg.orbit, epoch, duration)
    mid, dt, count = sample.grid(cfg.orbit, duration, 2)
    np.testing.assert_array_equal(dt, expected.seconds)
    np.testing.assert_allclose(mid, (expected.positions[:, 0] - epoch) * 86400, rtol=0, atol=1e-6)
    for factor in (4, 8, 16):
        mid, dt, n = sample.grid(cfg.orbit, duration, factor)
        assert n == int(np.ceil(count * 2 / factor))
        assert len(mid) == 2 * n + 1
        assert dt[-1] == pytest.approx(3.75)
        np.testing.assert_allclose(mid[::n] - dt[::n] / 2, np.arange(3) * period)
        np.testing.assert_allclose(np.cumsum(dt), mid + dt / 2)
        assert dt.sum() == pytest.approx(duration, abs=1e-8)


def test_independent_peaks_do_not_add_duration_and_replay_is_exact(monkeypatch, tmp_path_factory):
    # Leave room for the full cache key under long Windows sandbox temp paths.
    tmp_path = tmp_path_factory.mktemp("peak")
    cfg, epoch, _ = sample._setup("GEO")
    duration = 90000.0
    monkeypatch.setattr(sample, "_setup", lambda _: (cfg, epoch, duration))
    monkeypatch.setattr(sample, "verify_installation", lambda: None)

    def run(positions, protons, electrons):
        utc = (positions[:, 0] - epoch) * 86400
        peak = np.abs(utc - 86400.5) < 1e-5

        def fake(knots, background):
            y = np.full((len(utc), len(knots)), background, dtype=float)
            y[peak] *= 10
            return IreneSamples(y, np.ones(len(y)), np.zeros(len(y), bool), "a" * 64, "b" * 64)

        return fake(protons, 1), fake(electrons, 2)

    monkeypatch.setattr(sample, "run_irene", run)
    result = sample.sample(tmp_path, "GEO", 16)
    assert not result["cached_blocks"]
    for name, value in [("proton", 1), ("electron", 2)]:
        assert set(result["spectra"][name]["maximum_flux"]) == {10 * value}
        np.testing.assert_allclose(result["spectra"][name]["mission_fluence"], value * duration)
    monkeypatch.setattr(sample, "run_irene", lambda *a: pytest.fail("Unexpected restart"))
    replay = sample.sample(tmp_path, "GEO", 16)
    assert replay["cached_blocks"] == 6 and replay["spectra"] == result["spectra"]


def test_difference_rejects_hidden_channel_changes_and_never_credits_joint_zero():
    ref = Spectrum1D(
        (1.0, 2.0, 3.0),
        (0.0, 1000.0, 100.0),
        Unit.MEV,
        Unit.DIFFERENTIAL_FLUX,
        SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
        Particle.PROTON,
        RadiationSource.ERB,
        "diagnostic",
    )
    zero = replace(ref, y=(0.0, 0.0, 0.0))
    for src, baseline in [(ref, zero), (zero, ref)]:
        result = check.summary([check._difference(src, baseline)])
        assert result["zero_switches"] == 2 and result["below_one_percent"] is False
    assert check.summary([check._difference(zero, zero)])["below_one_percent"] is None
    assert check.summary([check._difference(ref, ref)])["below_one_percent"] is True
    # One channel exactly at 1% while the integral stays well below the limit.
    diff = check._difference(replace(ref, y=(0.0, 1000.0, 101.0)), ref)
    assert diff["channel_pct"] == 1 and diff["integral_pct"] < 0.1
    assert check.summary([diff])["below_one_percent"] is False
    with pytest.raises(ValueError):
        check._difference(replace(ref, x=(1.0, 2.0, 4.0)), ref)


def test_wait_only_for_incoming_report_and_reject_wrong_duration(tmp_path, monkeypatch):
    cfg, epoch, seconds = sample._setup("GEO")
    path = tmp_path / "GEO_8.json"
    report = dict(
        name="GEO",
        factor=8,
        schema=sample.SCHEMA,
        orbit=asdict(cfg.orbit),
        epoch=epoch,
        seconds=seconds - 1,
    )
    with pytest.raises(FileNotFoundError):
        check.assess(path)

    def finish(_wait):
        write_new_json_report(path, dict(report, sha256=sample._signature(report)))

    monkeypatch.setattr(check, "sleep", finish)
    with pytest.raises(ValueError, match="Incompatible orbit"):
        check.assess(path, check.monotonic() + 10)
