"""Use real five-year GEO quadrature with synthetic block reductions, no native jobs."""

import json

import numpy as np
import pytest

from radar.erb.irene import IreneMissionErbModel
from radar.erb.irene_io import IreneSamples
from radar.report_io import write_new_json_report
from scripts import audit_irene_full as replay
from scripts import check_irene_full as full
from scripts import check_irene_utc as utc


@pytest.fixture
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The offline audit must not call native IRENE.")

    def identity(name, spectra):
        assert name == "GEO"
        return {f"{d:g}": spectra for d in replay.DEPTHS}

    monkeypatch.setattr(full, "run_irene", forbidden)
    monkeypatch.setattr(full, "verify_installation", forbidden)
    monkeypatch.setattr(replay, "transport", identity)


def _blocks(folder, scale, count=5):
    cfg, epoch, duration = full._setup("GEO")
    for i, block in enumerate(full.mission_blocks(cfg.orbit, epoch, duration)):
        if i >= count:
            break
        if scale == 2:
            block = full._refine(cfg.orbit, epoch, block)
        key = full._key("GEO", scale, i, block)
        part = dict(key=key)
        for species, (_, grid) in full.SPECIES.items():
            # Deliberately fail the proton peak only; preserve all-zero electron pairs.
            value = float(species == "proton")
            part[species] = dict(
                peak=[value * scale] * len(grid),
                fluence=[value * key["seconds"]] * len(grid),
                diagnostics=dict(lm_positive_90=key["rows"], lm_fill_90=0, lm_other_90=0),
                flux_sha256="a" * 64, adiabat_sha256="b" * 64,
            )
        write_new_json_report(folder / f"GEO-{scale}" / f"{i:04d}.json",
                              dict(part, sha256=full._signature(part)))


@pytest.fixture
def case(tmp_path, offline):
    grids = []
    for scale in (1, 2):
        _blocks(tmp_path, scale)
        result = full.aggregate(tmp_path, "GEO", scale)
        write_new_json_report(tmp_path / f"GEO-{scale}-incident.json", result)
        result["layers"] = replay.transport("GEO", result["spectra"])
        write_new_json_report(tmp_path / f"GEO-{scale}-al.json", result)
        grids.append(result)
    write_new_json_report(tmp_path / "GEO-check.json", full.check_grids(*grids))
    return tmp_path


@pytest.mark.parametrize("local", [False, True])
def test_peak_replay_preserves_fluence_and_midpoint_archive(case, monkeypatch, local, tmp_path_factory):
    seen = []

    def native(positions, ap, ae, *, workers):
        seen.append(positions[:, 0])
        assert workers == 2
        n = len(positions)

        def sample(width, value):
            return IreneSamples(np.full((n, width), value), np.ones(n), np.zeros(n, bool),
                                "a" * 64, "b" * 64)

        return sample(len(ap), 3.), sample(len(ae), 0.)

    original = {p: p.read_bytes() for p in case.rglob("*.json")}
    monkeypatch.setattr(utc, "transport", replay.transport)
    monkeypatch.setattr(utc, "run_irene", native)
    cache = tmp_path_factory.mktemp("peak-rows") if local else None
    if local:
        from radar.erb import irene

        def fake_locations(folder, path, name, scale):
            assert folder == case and path == cache and name == "GEO"
            tracker = irene._PeakBrackets(1)
            tracker.update(np.array([1., 3., 5.]) / scale, np.array([0]), np.array([1]))
            return [tracker]

        monkeypatch.setattr(utc, "collect", lambda *a: None)
        monkeypatch.setattr(utc, "locations", fake_locations)
    report = utc.check(case, "GEO", cache)
    assert len(seen) == 2
    if not local:
        assert not np.intersect1d(*seen).size
    assert report["before"]["model"] == "irene_1.58.001_mean_mission_v1"
    expected = IreneMissionErbModel.version if local else IreneMissionErbModel.utc_version
    assert report["after"]["model"] == expected
    assert report["before"]["failed_integrals"] == 6
    assert report["after"]["failed_integrals"] == 0
    assert report["after"]["unscored_joint_zeros"] == 12
    for run in report["runs"]:
        peaks = run["mission_peaks" if local else "utc_peaks"]
        assert peaks["proton"]["rows"] == 3652 + (14 if local else 0)
        assert peaks["electron"]["changed_channels"] == 0
        assert run["status"] == "INCOMPLETE" and not run["normative_export_allowed"]
    assert original == {p: p.read_bytes() for p in case.rglob("*.json")}
    with pytest.raises(ValueError, match="Incomplete midpoint"):
        utc.check(case, "LEO")
    assert len(seen) == 2


def test_offline_matrix_keeps_missing_pairs_and_joint_zeros_unscored(case):
    before = {p: p.read_bytes() for p in case.rglob("*.json")}
    report = replay.audit(case)
    assert before == {p: p.read_bytes() for p in case.rglob("*.json")}
    assert report["status"] == "INCOMPLETE" and not report["normative_export_allowed"]
    assert report["audit_status"] == "PENDING" and report["verified_pairs"] == 24
    assert len(report["pairs"]) == report["expected_pairs"] == 72
    assert report["unscored_joint_zeros"] == 12
    assert report["failed_integrals"] == report["pairs_with_failed_channels"] == 6
    for row in report["pairs"]:
        if row["orbit"] != "GEO":
            assert row["audit_status"] == "PENDING" and "base" not in row
        elif row["particle"] == "electron":
            assert row["integral_status"] == "UNSCORED"
        elif row["kind"] == "maximum_flux":
            assert row["integral_status"] == "FAILED" and row["integral_percent"] == 50
            channels = row["failed_channels"]
            assert len(channels) == row["failed_nodes"]
            assert sum(c["signed_percent_of_refined_integral"] for c in channels) == pytest.approx(-50)
            assert all(c["absolute_delta"] == 1 and c["percent"] == 50 for c in channels)
        else:
            assert row["integral_status"] == "PASSED"
    geo = report["orbits"]["GEO"]
    assert geo["audit_status"] == "VERIFIED"
    coarse, fine = geo["grids"].values()
    assert fine["weight_sum_s"] == pytest.approx(157788000, abs=1e-5)
    assert fine["rows"] == 2 * coarse["rows"] == 95248
    assert fine["tail_rows"] == 2 * coarse["tail_rows"] > 0
    assert fine["last_cell_s"] * 2 == coarse["last_cell_s"] > 0
    assert fine["tail_s"] == coarse["tail_s"]


@pytest.mark.parametrize("filename", ["GEO-1-incident.json", "GEO-2-al.json", "GEO-check.json"])
def test_stale_report_invalidates_orbit_without_rewriting_it(case, filename):
    path = case / filename
    report = json.loads(path.read_bytes())
    if filename.endswith("-al.json"):
        report["layers"]["1"]["proton maximum_flux"]["y"][0] *= 2
    elif filename.endswith("-check.json"):
        report["failed_integrals"] = 0
    else:
        report["mission"]["launch_year"] += 1
    path.write_text(json.dumps(report), encoding="utf-8")
    result = replay.audit(case)
    assert result["audit_status"] == "INVALID" and result["verified_pairs"] == 0
    assert json.loads(path.read_bytes()) == report


def test_missing_check_cannot_be_substituted_by_replay(case):
    path = case / "GEO-check.json"
    path.unlink()
    result = replay.audit(case)
    assert result["orbits"]["GEO"]["missing_report"] == path.name and not path.exists()
    assert result["audit_status"] == "PENDING" and result["verified_pairs"] == 0


def test_last_turn_cannot_be_rounded_down_even_with_correct_weight_sum():
    meta = dict(irene_total_samples="47606", irene_quadrature_weight_sum_s="157788000",
                irene_blocks="5")
    with pytest.raises(ValueError, match="fractional turn"):
        replay._time("GEO", 1, meta)


def test_partial_run_still_checks_existing_blocks_and_rejects_gaps(tmp_path, offline):
    _blocks(tmp_path, 1, count=2)
    first = tmp_path / "GEO-1" / "0000.json"
    grid = replay.audit(tmp_path)["orbits"]["GEO"]["grids"]["1"]
    assert grid["audit_status"] == "PENDING" and grid["missing_block"] == "0002.json"
    record = json.loads(first.read_bytes())
    record["proton"]["flux_sha256"] = "d" * 64
    first.write_text(json.dumps(record), encoding="utf-8")
    assert replay.audit(tmp_path)["audit_status"] == "INVALID"
    first.unlink()
    grid = replay.audit(tmp_path)["orbits"]["GEO"]["grids"]["1"]
    assert grid["audit_status"] == "PENDING" and grid["verified_prefix_blocks"] == 0
    assert grid["unverified_trailing_block"] == "0001.json"
    write_new_json_report(first.parent / "0002.json", record)
    grid = replay.audit(tmp_path)["orbits"]["GEO"]["grids"]["1"]
    assert grid["audit_status"] == "INVALID" and "Gap" in grid["error"]


def test_bin_impacts_use_edges_not_center_spacing_and_keep_zero_transitions():
    a = dict(x=[1, 4], edges=[0, 2, 7], y=[2, 0], unit="test", integral=4)
    b = dict(a, y=[0, 1], integral=5)
    first, last = replay._channels(a, b, full.compare(a, b))
    assert first["percent"] is None and first["signed_integral_delta"] == 4
    assert first["signed_percent_of_refined_integral"] == 80
    assert last["percent"] == 100 and last["signed_integral_delta"] == -5
    assert last["signed_percent_of_refined_integral"] == -100
    with pytest.raises(ValueError, match="integral"):
        replay._channels(a, dict(b, integral=6), full.compare(a, b))
