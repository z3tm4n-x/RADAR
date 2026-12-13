"""Execution schedule checks, independent of the installed IRENE distribution."""

from concurrent.futures import ProcessPoolExecutor
from threading import Barrier, Lock

import numpy as np
import pytest

from radar.erb import irene_cli as cli
from radar.erb import irene_shielding as shielding
from radar.erb.irene_io import IreneScenario


@pytest.mark.parametrize("workers", [0, -1, 5, True, 2.0])
def test_bad_limit_rejected(workers):
    with pytest.raises(ValueError, match="workers"):
        cli.worker_count(workers)


@pytest.mark.parametrize("workers", [1, 2, 3, 4])
def test_inclusive_ranges_cover_every_id_once(workers):
    for n in (1, 2, 10, 39, 40):
        a, b = 1000 - n, 999
        spans = list(cli._ranges(a, b, workers))
        assert len(spans) == min(workers, n)
        assert [k for lo, hi in spans for k in range(lo, hi + 1)] == list(range(a, b + 1))


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("Perturbed", {"AP9": 2, "AE9": 2}),
        ("MonteCarlo", {"AP9": 1, "AE9": 3}),
    ],
)
def test_isolated_writers_emit_ordered_pairs(monkeypatch, tmp_path, mode, expected):
    p = np.array([[61042.0, 1.0, 2.0, 3.0], [61043.0, 4.0, 5.0, 6.0]])
    epoch = 61041.0 if mode == "MonteCarlo" else None
    scenario = IreneScenario(mode, 7, epoch)
    barrier = Barrier(4, timeout=10)
    outputs = {}
    lock = Lock()

    def produce(root, folder, pos, name, grid, *, scenario, last):
        assert root == tmp_path and scenario.epoch_mjd == epoch
        np.testing.assert_array_equal(np.loadtxt(folder / "points.csv", delimiter=","), p)
        with lock:
            assert folder not in outputs
            outputs[folder] = (name, scenario.number, last)
        barrier.wait()

    def read(folder, pos, name, grid, scenario):
        assert len(outputs) == 4
        model, lo, hi = outputs[folder]
        assert model == name and lo <= scenario.number <= hi
        return name, scenario.number

    monkeypatch.setattr(cli, "_validate_request", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(cli, "_produce", produce)
    monkeypatch.setattr(cli, "_read_one", read)
    results = list(
        cli.run_irene_batch(p, (0.1, 0.2), (0.04, 0.1), start=scenario, last=18, workers=4)
    )
    assert results == [(i, ("AP9", i), ("AE9", i)) for i in range(7, 19)]
    for name, num in expected.items():
        assert sum(model == name for model, _, _ in outputs.values()) == num
    assert all(not folder.exists() for folder in outputs)


def test_failure_never_yields_a_partial_pair(tmp_path, monkeypatch):
    attempted = []

    def broken(root, folder, pos, name, grid, *, scenario, last):
        if name == "AE9" and scenario.number == 1:
            raise cli.IreneError("failed group")

    monkeypatch.setattr(cli, "_validate_request", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(cli, "_produce", broken)
    monkeypatch.setattr(cli, "_read_one", lambda *a: attempted.append(a))
    with pytest.raises(cli.IreneError, match="failed group"):
        list(
            cli.run_irene_batch(
                np.array([[61042.0, 1.0, 2.0, 3.0]]),
                (0.1, 0.2),
                (0.04, 0.1),
                start=IreneScenario("Perturbed", 1),
                last=10,
                workers=4,
            )
        )
    assert not attempted


def test_parallel_secondary_retains_every_bin_and_peak_time():
    tables = shielding.load_normative_shielding_tables(include_hze=False)
    y = np.zeros((3, len(shielding.KNOTS["AP9"])))
    y[0, 4], y[1, 5], y[2, 5] = 2, 1, 1
    positions = np.array(
        [[61042.0, 1.0, 2.0, 3.0], [61043.0, 4.0, 5.0, 6.0], [61044.0, 7.0, 8.0, 9.0]]
    )

    def transfer(pool):
        obj = shielding._Transfer("AP9", 0.01, tables, 100.0, pool=pool)
        obj.observe(y[:2], positions[:2])
        obj.observe(y[2:], positions[2:])
        return obj.report(), obj.fluence(y.sum(0)), obj.secondary

    reference = transfer(None)
    with ProcessPoolExecutor(max_workers=2) as pool:
        parallel = transfer(pool)
    assert parallel[:2] == reference[:2]
    assert sum(parallel[0]["secondary"]) > 0
    assert parallel[2].maps.keys() == reference[2].maps.keys()
    for end, matrix in reference[2].maps.items():
        np.testing.assert_array_equal(parallel[2].maps[end], matrix)


def test_standalone_fluence_keeps_direct_operator_and_layer_order():
    values = {s: np.zeros(len(x)) for s, x in shielding.KNOTS.items()}
    values["AP9"][5] = 100.0
    values["AE9"][7] = 50.0
    depths = (0.01, 1.0)
    reference = shielding.ScenarioShields(depths, peak=False, seconds=100.0).report(values)
    with ProcessPoolExecutor(max_workers=2) as pool:
        actual = shielding.ScenarioShields(depths, peak=False, seconds=100.0, pool=pool).report(
            values
        )
    assert actual == reference
    assert [layer["al_g_cm2"] for layer in actual["layers"]] == list(depths)
    assert sum(actual["layers"][0]["AP9"]["secondary"]) > 0
