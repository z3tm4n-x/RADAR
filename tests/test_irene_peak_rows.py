"""Synthetic midpoint archives: no installation, subprocess, or mission run."""

import json

import numpy as np
import pytest

from radar.erb.irene_io import IreneSamples
from radar.report_io import write_new_json_report
from scripts import check_irene_full as full
from scripts import irene_peak_rows as rows


@pytest.fixture
def archive(tmp_path, monkeypatch):
    folder = tmp_path / "cells"
    monkeypatch.setitem(rows.BLOCKS, "GEO", 2)
    monkeypatch.setattr(full, "SPECIES", {
        "proton": ((1., 3., 5.), (1., 2., 3., 5.)),
        "electron": ((2., 4., 6.), (2., 3., 4., 6.)),
    })
    cfg, epoch, _ = full._setup("GEO")
    blocks = [
        rows.MissionBlock(
            np.column_stack((epoch + (np.array([5., 15.]) + 20 * i) / 86400, np.ones((2, 3)))),
            np.full(2, 10.),
        ) for i in range(2)
    ]
    monkeypatch.setattr(rows, "mission_blocks", lambda *args: iter(blocks))
    monkeypatch.setattr(rows.cli, "_validate_request", lambda *args: tmp_path)
    calls = []
    native = {}

    def run(root, work, positions, label, knots, *, scenario):
        assert root == tmp_path and scenario is None
        job, flux = native[positions.tobytes(), label, knots]
        calls.append(job)
        n = len(positions)
        return IreneSamples(flux, np.ones(n), np.zeros(n, bool), "a" * 64, "b" * 64)

    monkeypatch.setattr(rows.cli, "_run_one", run)
    # Values at the first two knots peak at opposite ends of each block.
    # Their interpolated midpoint is tied at 5, not the mean of the maxima.
    a, b, zero = (9., 9.), (8., 10.), (0., 0.)
    for scale, pairs in [(1, [(a, zero), (b, a)]), (2, [(zero, b), (a, a)])]:
        for i, pair in enumerate(pairs):
            block = blocks[i] if scale == 1 else full._refine(cfg.orbit, epoch, blocks[i])
            part = dict(key=full._key("GEO", scale, i, block))
            for sp, (left, right) in zip(full.SPECIES, pair, strict=True):
                flux = np.zeros((len(block.seconds), 3))
                if left:
                    flux[0, :2] = left, 10 - left
                    flux[-1, :2] = 10 - right, right
                label = "AP9" if sp == "proton" else "AE9"
                native[block.positions.tobytes(), label, full.SPECIES[sp][0]] = (scale, i, sp), flux
                part[sp] = dict(peak=[left, 5. if left else 0., right, 0.],
                                flux_sha256="a" * 64, adiabat_sha256="b" * 64)
            path = folder / f"GEO-{scale}" / f"{i:04d}.json"
            write_new_json_report(path, dict(part, sha256=full._signature(part)))
    return folder, blocks[0], calls


def test_collect_independent_winners_and_resume_without_native_calls(archive, tmp_path):
    folder, _, calls = archive
    expected = {
        1: {0: {"proton": [0, 1]}, 1: {"proton": [2], "electron": [0, 1, 2]}},
        2: {0: {"electron": [1, 2]}, 1: {"proton": [0, 1, 2], "electron": [0]}},
    }
    for scale, selection in expected.items():
        assert rows.winners(folder, "GEO", scale) == selection
    cache = tmp_path / "cache"
    rows.collect(folder, cache, ["GEO"], workers=2)
    jobs = [(s, i, sp) for s, blocks in expected.items() for i, maps in blocks.items() for sp in maps]
    assert sorted(calls) == sorted(jobs)
    saved = {p: p.read_bytes() for p in cache.glob("*.json")}
    for s, i, sp in jobs:
        raw = saved[cache / f"GEO-{s}-{i:04d}-{sp}.json"]
        assert json.loads(raw)["indices"] == [0, 0, 2 * s - 1, 0]
    calls.clear()
    rows.collect(folder, cache, ["GEO"], workers=1)
    assert not calls and saved == {p: p.read_bytes() for p in cache.glob("*.json")}


@pytest.mark.parametrize("scale", [1, 2])
def test_archived_brackets_match_contiguous_streaming_reduction(archive, tmp_path, scale):
    folder, _, calls = archive
    cache = tmp_path / "cache"
    with pytest.raises(FileNotFoundError):
        rows.locations(folder, cache, "GEO", scale)
    assert not calls
    rows.collect(folder, cache, ["GEO"], workers=2)
    calls.clear()
    trackers = rows.locations(folder, cache, "GEO", scale)
    assert not calls
    cfg, epoch, _ = full._setup("GEO")
    for (sp, grids), tracker in zip(full.SPECIES.items(), trackers, strict=True):
        live = full.model._MissionIntegral(*grids)
        for b in rows.mission_blocks(cfg.orbit, epoch, 40.):
            part = b if scale == 1 else full._refine(cfg.orbit, epoch, b)
            samples = rows.cli._run_one(
                tmp_path, tmp_path, part.positions, "AP9" if sp == "proton" else "AE9",
                grids[0], scenario=None,
            )
            live.observe(samples, part.seconds, (part.positions[:, 0] - epoch) * 86400)
        np.testing.assert_array_equal(live.brackets.triples, tracker.triples)
        np.testing.assert_array_equal(live.brackets.instants(40.), tracker.instants(40.))


@pytest.mark.parametrize("fault", ["sha256", "index", "scale", "orbit"])
def test_winners_reject_corrupt_or_misplaced_block(archive, fault):
    folder, _, _ = archive
    path = folder / "GEO-1" / "0000.json"
    part = json.loads(path.read_bytes())
    part.pop("sha256")
    if fault != "sha256":
        part["key"][fault] = {"index": 1, "scale": 2, "orbit": "LEO"}[fault]
    part["sha256"] = "0" * 64 if fault == "sha256" else full._signature(part)
    path.write_text(json.dumps(part), encoding="utf-8")
    with pytest.raises(ValueError):
        rows.winners(folder, "GEO", 1)


@pytest.mark.parametrize("fault", ["flux_sha256", "adiabat_sha256", "peak"])
def test_native_mismatch_never_creates_cache(archive, tmp_path, fault):
    folder, block, _ = archive
    part = json.loads((folder / "GEO-1" / "0000.json").read_bytes())
    part.pop("sha256")
    if fault == "peak":
        part["proton"]["peak"][1] = float(np.nextafter(5., 6.))
    else:
        part["proton"][fault] = "c" * 64
    path = tmp_path / "rows.json"
    with pytest.raises(ValueError):
        rows.recover(path, part, block, "proton")
    assert not path.exists()


@pytest.mark.parametrize("fault", ["sha256", "species", "block", "length", -1, 2, 0.5, True])
def test_recover_rejects_bad_cache_without_overwrite_or_retry(archive, tmp_path, fault):
    folder, block, calls = archive
    part = json.loads((folder / "GEO-1" / "0000.json").read_bytes())
    part.pop("sha256")
    key = dict(block=full._signature(part), species="proton")
    indices = [0, 0, 1, 0]
    if fault == "species":
        key["species"] = "electron"
    elif fault == "block":
        key["block"] = "f" * 64
    elif fault == "length":
        indices.pop()
    elif fault != "sha256":
        indices[1] = fault
    record = dict(key=key, indices=indices)
    record["sha256"] = "0" * 64 if fault == "sha256" else full._signature(record)
    path = tmp_path / "rows.json"
    write_new_json_report(path, record)
    with pytest.raises(ValueError):
        rows.recover(path, part, block, "proton")
    assert not calls and json.loads(path.read_bytes()) == record
