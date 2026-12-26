"""Offline safeguards for the multi-hour Stage 4 runs."""

import json
from pathlib import Path

import numpy as np
import pytest

from radar.erb.irene_io import IreneSamples
from scripts import check_irene_full as full
from scripts.check_irene_mean_al import DEPTHS


def _sample(rows):
    n = len(rows)
    return IreneSamples(rows, np.ones(n), np.zeros(n, bool), "a" * 64, "b" * 64)


def _cells(orbit, epoch, duration):
    # Three unequal time intervals; both a block boundary and a clipped tail.
    for edges in (np.array([0., .4, .8]), np.array([.8, 1.])):
        mid = epoch + (edges[1:] + edges[:-1]) * duration / 172800
        yield full.MissionBlock(np.column_stack((mid, np.ones((len(mid), 3)))),
                                np.diff(edges) * duration)


def _fake(monkeypatch):
    monkeypatch.setattr(full, "mission_blocks", _cells)
    monkeypatch.setattr(full, "verify_installation", lambda: None)
    _, epoch, duration = full._setup("HEO")

    def run(p, ap, ae, *, workers):
        x = (p[:, 0] - epoch) * 86400 / duration
        return (_sample(np.repeat(x[:, None], len(ap), axis=1)),
                _sample(np.repeat((1 - x[:, None]), len(ae), axis=1)))

    monkeypatch.setattr(full, "run_irene", run)
    return duration


def test_paired_mission_grids_include_tail_and_do_not_mix_peak_and_time(tmp_path, monkeypatch):
    duration = _fake(monkeypatch)
    for factor, pmax, emax in ((1, .9, .8), (2, .95, .9)):
        full.collect(tmp_path, "HEO", factor, workers=2)
        report = full.aggregate(tmp_path, "HEO", factor)
        assert report["status"] == "INCOMPLETE" and not report["normative_export_allowed"]
        meta = report["metadata"]
        assert int(meta["irene_total_samples"]) == 3 * factor
        assert float(meta["irene_quadrature_weight_sum_s"]) == pytest.approx(duration)
        for species, peak in (("proton", pmax), ("electron", emax)):
            data = report["spectra"]
            np.testing.assert_allclose(data[species + " mission_fluence"]["y"], .5 * duration)
            np.testing.assert_allclose(data[species + " maximum_flux"]["y"], peak)
            assert data[species + " maximum_flux"]["unit"] != data[species + " mission_fluence"]["unit"]
    monkeypatch.setattr(full, "run_irene", lambda *a, **k: pytest.fail("unnecessary rerun"))
    full.collect(tmp_path, "HEO", 2)


def test_missing_changed_or_reordered_block_is_not_a_valid_mission(tmp_path, monkeypatch):
    _fake(monkeypatch)
    with pytest.raises(FileNotFoundError):
        full.aggregate(tmp_path, "HEO", 1)
    full.collect(tmp_path, "HEO", 1)
    folder = tmp_path / "HEO-1"
    first = folder / "0000.json"
    stored = json.loads(first.read_bytes())
    with pytest.raises(ValueError, match="incompatible"):
        full._load(folder / "0001.json", stored["key"])
    stored["proton"]["peak"][0] *= 2
    damaged = folder / "damaged.json"
    full.write_new_json_report(damaged, stored)
    with pytest.raises(ValueError, match="Damaged"):
        full._load(damaged, stored["key"])
    with pytest.raises(ValueError, match="Different"):
        full._save(first, stored)
    with pytest.raises(FileNotFoundError):
        full._receive(Path(tmp_path) / "missing.json", {}, 0)


def test_equal_total_time_does_not_hide_a_gap(tmp_path, monkeypatch):
    _fake(monkeypatch)

    def shifted(*args):
        first, last = _cells(*args)
        yield first
        last.positions[0, 0] += 1 / 86400
        yield last

    monkeypatch.setattr(full, "mission_blocks", shifted)
    full.collect(tmp_path, "LEO", 1)
    with pytest.raises(ValueError, match="gap"):
        full.aggregate(tmp_path, "LEO", 1)


def test_offline_reports_replay_both_grids_without_native_jobs(tmp_path, monkeypatch):
    from scripts import check_irene_mean_al

    _fake(monkeypatch)

    def identity(name, spectra):
        assert name == "LEO"
        return {f"{d:g}": spectra for d in DEPTHS}

    monkeypatch.setattr(check_irene_mean_al, "transport", identity)
    full.reports(tmp_path, ["LEO"], [1, 2], 0, run_workers=1)
    path = tmp_path / "LEO-check.json"
    original = path.read_bytes()
    result = json.loads(original)
    # Linear flux, so the two midpoint grids integrate identically, but
    # miss the continuous peak by different amounts.
    assert result["failed_integrals"] == 12 and result["nonzero_integral_pairs"] == 24
    monkeypatch.setattr(full, "run_irene", lambda *a, **k: pytest.fail("native call"))
    monkeypatch.setattr(full, "verify_installation", lambda: pytest.fail("installation needed"))
    full.reports(tmp_path, ["LEO"], [1, 2], 0)
    assert path.read_bytes() == original


def test_numerical_check_separates_joint_zero_transition_and_shape():
    def dataset(scale):
        data = dict(scale=scale, mission={}, orbit={}, model="mean",
                    metadata={"irene_total_samples": str(3 * scale)}, layers={})
        for d in DEPTHS:
            row = {}
            for label, y in (("proton maximum_flux", [0., 0.]),
                             ("electron maximum_flux", [0., 1.] if scale == 1 else [0., 0.]),
                             ("proton mission_fluence", [scale, 4 - scale]),
                             ("electron mission_fluence", [1., 1.])):
                row[label] = dict(x=[1., 2.], y=y, unit="unit", integral=sum(y) / 2)
            data["layers"][f"{d:g}"] = row
        return data

    a, b = dataset(1), dataset(2)
    result = full.check_grids(a, b)
    assert result["unscored_joint_zeros"] == 6 and result["nonzero_integral_pairs"] == 18
    assert result["failed_integrals"] == 6 and result["pairs_with_failed_channels"] == 12
    assert result["layers"]["1"]["proton mission_fluence"]["integral_percent"] == 0
    with pytest.raises(ValueError, match="Incompatible"):
        full.check_grids(b, a)
