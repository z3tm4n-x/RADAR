"""4.9: exact reuse only, including error paths and the two mission modes."""

from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from radar.erb import irbem, irene, irene_mission, mcilwain
from radar.erb.irbem import Track
from radar.erb.resources import load_ae8_ap8_radbelt_maps
from radar.erb.workers import ae8_pool, ae8_workers, erb_workers, mean_limit, ordered_pairs
from radar.gcr.parameters import get_gost_gcr_ion_parameters, get_ost_gcr_ion_parameters
from radar.erb.model import ErbModelInput
from radar.local_cache import cache_directory, entry, local_cache
from radar.shielding import mission_local as local
from test_irene_refined_mission import _blocks, _config, _maps
from test_mission_local import config


def test_cache_is_opt_in_atomic_and_bounded(tmp_path):
    a = entry(tmp_path, "test", b"one")
    b = entry(tmp_path, "test", b"two")
    with local_cache(tmp_path):
        assert cache_directory() == tmp_path
        a.store(b"1234")
        assert a.load(4) == b"1234" and a.load(3) is None
        b.path.write_bytes(a.path.read_bytes())
        assert b.load(4) is None
        b.store(b"5678")
        assert b.load(4) == b"5678"
    assert cache_directory() is None


def test_irene_cache_observes_weights_stitches_and_probes(tmp_path, monkeypatch):
    cfg = _config()
    job = ErbModelInput(cfg)
    model = irene.IreneMissionErbModel(scale=2)
    calls = []

    def run(*args, **kw):
        calls.append(len(args[0]))
        return _maps(*args, **kw)

    monkeypatch.setattr(irene_mission, "mission_blocks", _blocks)
    monkeypatch.setattr(irene, "run_irene", run)
    monkeypatch.setattr(irene, "verify_installation", lambda home: tmp_path)
    expected = model.calculate(job)
    assert len(calls) == 3
    with local_cache(tmp_path):
        assert model.calculate(job) == expected
        assert len(calls) == 6
        assert model.calculate(job) == expected
        assert len(calls) == 6
        files = list(tmp_path.glob("irene-*.bin"))
        assert len(files) == 3
        files[0].write_bytes(b"corrupt")
        assert model.calculate(job) == expected
        assert len(calls) == 7
        # The 1x and 2x tracks share a calendar but not positions or weights.
        irene.IreneMissionErbModel(scale=1).calculate(job)
        assert len(calls) == 10

        def missing(_):
            raise ValueError("unavailable")

        monkeypatch.setattr(irene, "verify_installation", missing)
        with pytest.raises(ValueError, match="unavailable"):
            model.calculate(job)


@pytest.mark.parametrize("scale", [1, 2])
def test_mean_reversed_completion_preserves_peak_neighbours_and_cache(tmp_path, monkeypatch, scale):
    model = irene.IreneMissionErbModel(scale=scale)
    job = ErbModelInput(_config())
    monkeypatch.setattr(irene_mission, "mission_blocks", _blocks)
    monkeypatch.setattr(irene, "verify_installation", lambda home: tmp_path)
    monkeypatch.setattr(irene, "run_irene", _maps)
    expected = model.calculate(job)
    done = Event()
    order = []

    def run(p, ap, ae, **kwargs):
        samples = _maps(p, ap, ae)
        if len(p) == scale:
            assert done.wait(timeout=10)
        order.append(len(p))
        if len(p) == 2 * scale:
            done.set()
        return samples

    monkeypatch.setattr(irene, "run_irene", run)
    with local_cache(tmp_path), erb_workers(4):
        assert model.calculate(job) == expected
        assert order[:2] == [2 * scale, scale] and order[2] > 6
        assert model.calculate(job) == expected
        assert len(order) == 3
    assert mean_limit() is None


@pytest.mark.parametrize("workers", range(1, 7))
def test_mean_queue_limit_and_order(workers):
    submitted = []

    def jobs():
        for i in range(13):
            submitted.append(i)
            yield i

    results = ordered_pairs(lambda i: i, jobs(), workers)
    for i, value in enumerate(results):
        assert value == i
        assert len(submitted) == min(i + max(1, workers // 2), 13)
    assert submitted == list(range(13))


def test_mean_uses_one_native_worker_for_serial_limit(monkeypatch):
    monkeypatch.setattr(irene_mission, "mission_blocks", _blocks)
    calls = []

    def run(p, ap, ae, *, home, workers):
        calls.append(workers)
        return _maps(p, ap, ae)

    monkeypatch.setattr(irene, "run_irene", run)
    with erb_workers(1):
        irene.IreneMissionErbModel().calculate(ErbModelInput(_config()))
    assert calls == [1, 1, 1]


def test_mean_retries_only_the_failed_pair_before_probing(tmp_path, monkeypatch):
    model = irene.IreneMissionErbModel()
    job = ErbModelInput(_config())
    monkeypatch.setattr(irene_mission, "mission_blocks", _blocks)
    monkeypatch.setattr(irene, "verify_installation", lambda home: tmp_path)
    monkeypatch.setattr(irene, "run_irene", _maps)
    expected = model.calculate(job)
    calls = []

    def broken(p, ap, ae, **kwargs):
        calls.append(len(p))
        protons, electrons = _maps(p, ap, ae)
        if len(p) == 2:
            electrons = replace(electrons, flux=electrons.flux[:-1])
        return protons, electrons

    monkeypatch.setattr(irene, "run_irene", broken)
    with local_cache(tmp_path), erb_workers(6), pytest.raises(ValueError, match="missing"):
        model.calculate(job)
    assert sorted(calls) == [1, 2]
    assert len(list(tmp_path.glob("irene-*.bin"))) == 1
    assert mean_limit() is None

    def valid(p, ap, ae, **kwargs):
        calls.append(len(p))
        return _maps(p, ap, ae)

    monkeypatch.setattr(irene, "run_irene", valid)
    with local_cache(tmp_path), erb_workers(4):
        assert model.calculate(job) == expected
    assert len(calls) == 4 and calls[2] == 2 and calls[3] > 6


def test_persistent_gl4_exact_per_depth_and_rebuild(tmp_path: Path, monkeypatch):
    if not local.LIB.is_file():
        pytest.skip("GL4 native build required")
    monkeypatch.setattr(local, "prepared_directory", lambda: tmp_path / "empty")
    c = config()
    c = replace(c, shielding=replace(c.shielding, thicknesses_g_cm2=(1.0, 3.0)))
    calls = []

    def synthetic(self, energies, d, edges, halves, workers):
        calls.append(d)
        samples = np.zeros((len(energies), len(edges)))
        samples[:, 0] = 1.0
        return samples

    monkeypatch.setattr(local.Responses, "compute", synthetic)
    with local_cache(tmp_path):
        first = local.LocalMissionGL4.for_config(c)
        first._response("sep2", 1.0)
        reordered = replace(c, shielding=replace(c.shielding, thicknesses_g_cm2=(1.0,)))
        next_run = local.LocalMissionGL4.for_config(reordered)
        assert first.fingerprint != next_run.fingerprint
        for key in ("sep2", "gcr2", "ap8", "ap9"):
            old, new = first._response(key, 1.0), next_run._response(key, 1.0)
            for field in (
                "counts",
                "below",
                "cut150",
                "outside",
                "missing",
                "depth_budget_exceeded",
            ):
                np.testing.assert_array_equal(getattr(old, field), getattr(new, field))
        assert calls == [1.0]
        (item,) = tmp_path.glob("gl4-*.bin")
        item.write_bytes(b"truncated")
        local.LocalMissionGL4.for_config(c)._response("ap9", 1.0)
        first._response("gcr2", 3.0)
        changed = replace(c, mission=replace(c.mission, launch_year=2027))
        local.LocalMissionGL4.for_config(changed)._response("ap8", 1.0)
        assert calls == [1.0, 1.0, 3.0, 1.0]


def test_all_map_row_boundaries_match_original_lookup():
    layers = 0
    for table in load_ae8_ap8_radbelt_maps().values():
        upper = int(15.6 * table.descriptor[4])
        for start, (_, offsets) in table._row_index.items():
            layers += 1
            cases = {0, upper}
            for offset in offsets:
                shell = table._m(start, offset + 2)
                cases.update((shell - 1, shell, shell + 1))
            for il in cases:
                if 0 <= il <= upper:
                    assert table._bracket(start, il) == table._scan_bracket(start, il)
    assert layers == 76


def test_radbelt_cache_reweights_and_requires_identical_positions(tmp_path, monkeypatch):
    table = load_ae8_ap8_radbelt_maps()["AP8MIN"]
    track = Track("jc60", np.array([1.3, 1.6]), np.array([1.0, 1.1]), 0)
    weights = np.array([0.2, 0.8])

    def calc(t, w=None):
        return mcilwain._evaluate_map(table, t, (1.0, 5.0, 10.0), proton=True, weights=w)

    expected = calc(track, weights)
    with monkeypatch.context() as tiny:
        tiny.setattr(mcilwain, "_MAX_MAP_CELLS", 3)
        batched = calc(track, weights)
        for field in ("mean_gt", "peak", "flags", "regular_peak"):
            np.testing.assert_array_equal(getattr(batched, field), getattr(expected, field))
    with local_cache(tmp_path):
        initial = calc(track)
        assert not np.array_equal(initial.mean_gt, expected.mean_gt)

        def fail(*args, **kw):
            raise AssertionError("map requested")

        monkeypatch.setattr(type(table), "log_integral_flux_gt_e", fail)
        actual = calc(track, weights)
        for field in ("mean_gt", "peak", "flags", "regular_peak"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
        with pytest.raises(AssertionError, match="map requested"):
            calc(replace(track, shell=np.nextafter(track.shell, 2.0)))
        (item,) = tmp_path.glob("radbelt-*.bin")
        item.write_bytes(b"corrupt")
        with pytest.raises(AssertionError, match="map requested"):
            calc(track)


@pytest.mark.parametrize("lookup", [get_ost_gcr_ion_parameters, get_gost_gcr_ion_parameters])
def test_gcr_parameter_mapping_is_not_shared(lookup):
    params = lookup()
    key, value = params.popitem()
    assert lookup()[key] == value


def test_field_cache_uses_binary_field_and_ordered_geo_points(tmp_path, monkeypatch):
    calls = []

    def solve(t, points, *, options, **kwargs):
        calls.append(options[-1])
        return {"Lm": [-1.4, -1e31], "Blocal": [16000.0, 0.0]}

    api = SimpleNamespace(
        config={"ncpus": 4}, get_Lstar=solve, Coords=lambda *a, **k: a[0], Ticktock=lambda *a: a[0]
    )
    monkeypatch.setattr(irbem, "historical_modules", lambda: (api,) * 4)
    monkeypatch.setattr(irbem, "irbem_binary_sha256", lambda: "first")
    points = tuple(
        SimpleNamespace(theta_rad=0.5, longitude_rad=lng, radius_km=6780.0) for lng in (1.0, 2.0)
    )
    with local_cache(tmp_path):
        expected, _ = irbem.historical_tracks(points)
        actual = irbem.historical_peak_track(points)
        np.testing.assert_array_equal(expected.ratio, actual.ratio)
        assert np.isnan(actual.shell[1]) and actual.negative_lm_count == 1
        assert calls == [2, 3]
        irbem.historical_peak_track(points[::-1])
        monkeypatch.setattr(irbem, "irbem_binary_sha256", lambda: "second")
        irbem.historical_peak_track(points)
        assert calls == [2, 3, 2, 2]
    assert api.config["ncpus"] == 4


def test_field_worker_does_not_publish_a_failed_chunk(tmp_path, monkeypatch):
    api = SimpleNamespace(config={"ncpus": 4}, Coords=lambda *a, **k: a[0], Ticktock=lambda *a: a[0])

    def fail(*args, **kwargs):
        assert api.config["ncpus"] == 1
        raise irbem.IrbemError("native failure")

    api.get_Lstar = fail
    monkeypatch.setattr(irbem, "historical_modules", lambda: (api,) * 4)
    monkeypatch.setattr(irbem, "irbem_binary_sha256", lambda: "current")
    point = SimpleNamespace(theta_rad=.5, longitude_rad=1., radius_km=6780.)
    with local_cache(tmp_path), ae8_workers(1):
        with pytest.raises(irbem.IrbemError, match="native failure"):
            irbem.historical_peak_track((point,))
        with pytest.raises(irbem.IrbemError, match="binary changed"):
            irbem._trace_chunk(2, "stale", np.zeros((1, 3)))
    assert api.config["ncpus"] == 4 and not list(tmp_path.iterdir())
    assert ae8_pool() is None
