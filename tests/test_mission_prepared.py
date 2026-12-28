"""GL4 preparation must not change the source measure or the transport recipe."""
from dataclasses import replace
from math import inf, nextafter

import numpy as np
import pytest

from radar.__main__ import main
from radar.local_cache import entry
from radar.project_io import save_project_file
from radar.shielding import mission_local as gl4
from radar.shielding.mission_prepared import PreparedRows
from test_mission_local import config


class Probe:
    def __init__(self):
        self.calls = []

    def compute(self, energies, d, edges, halves, workers):
        assert halves == 1
        self.calls.append(energies)
        x = np.asarray(energies)
        return np.column_stack((x, d * x, x >= 2.))


def test_exact_rows_only_and_no_writes_during_a_run(tmp_path):
    p = Probe()
    store = PreparedRows(tmp_path, b"fixed", preparing=True)
    edges = (1., 2., 4.)
    store.compute(p, [1., 2., 4.], 1., edges, 3)
    (item,) = tmp_path.iterdir()
    before = item.read_bytes()
    read = PreparedRows(tmp_path, b"fixed")
    moved = nextafter(2., inf)
    values = [.1, 1., 2., moved, 5.]
    result = read.compute(p, values, 1., edges, 4)
    assert p.calls[-1] == [.1, moved, 5.]
    np.testing.assert_array_equal(result, Probe().compute(values, 1., edges, 1, 1))
    assert (read.reused, read.computed) == (2, 3)
    assert item.read_bytes() == before
    store.compute(p, values, 1., edges, 1)
    p.calls.clear()
    read.compute(p, sorted([*values, 4.]), 1., edges, 1)
    assert not p.calls
    read.compute(p, values, nextafter(1., inf), edges, 1)
    read.compute(p, values, 1., (1., moved, 4.), 1)
    PreparedRows(tmp_path, b"other").compute(p, values, 1., edges, 1)
    assert p.calls == [values] * 3
    item.write_bytes(before[:-1])
    read.compute(p, values, 1., edges, 1)
    assert p.calls == [values] * 4
    assert item.read_bytes() == before[:-1]


@pytest.mark.parametrize("column,value", [(0, 1.), (1, -1.), (2, np.nan), (3, .5)])
def test_invalid_rows_with_valid_checksum_are_recomputed(tmp_path, column, value):
    p = Probe()
    edges = (1., 2., 4.)
    item = entry(tmp_path, "gl4-rows-v1", b"fixed" + np.asarray((1., *edges), "<f8").tobytes())
    rows = np.array([[1., 99., 99., 0.], [2., 99., 99., 1.]], dtype="<f8")
    rows[1, column] = value
    item.store(rows.tobytes())
    assert item.load(1024) == rows.tobytes()
    read = PreparedRows(tmp_path, b"fixed")
    actual = read.compute(p, [1., 2.], 1., edges, 1)
    assert p.calls == [[1., 2.]]
    np.testing.assert_array_equal(actual, [[1., 1., 0.], [2., 2., 1.]])


def test_prepare_cli_rejects_legacy_grids(tmp_path, capsys):
    project = tmp_path / "legacy.json"
    save_project_file(project, replace(config(), mission_grid_v3=False))
    assert main(["prepare-gl4", str(project)]) == 1
    assert "mission_grid_v3" in capsys.readouterr().err


@pytest.mark.skipif(not gl4.LIB.is_file(), reason="native GL4 required")
def test_prepare_cli_reads_project_without_running_erb(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gl4, "prepared_directory", lambda: tmp_path / "prepared")
    cfg = config(irene=True)
    project = tmp_path / "input.json"
    save_project_file(project, replace(cfg, shielding=replace(
        cfg.shielding, thicknesses_g_cm2=(.1, 1.),
    )))
    before = project.read_bytes()
    calls = []

    def synthetic(self, energies, d, edges, halves, workers):
        calls.append(d)
        return np.zeros((len(energies), len(edges)))

    monkeypatch.setattr(gl4.Responses, "compute", synthetic)
    assert main(["prepare-gl4", str(project)]) == 0
    assert main(["prepare-gl4", str(project)]) == 0
    assert calls == [.1, 1.]
    assert capsys.readouterr().out.count("рассчитано 0") == 2
    assert project.read_bytes() == before


@pytest.mark.skipif(not gl4.LIB.is_file(), reason="native GL4 required")
def test_mixed_mission_reassembles_every_matrix_and_all_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(gl4, "prepared_directory", lambda: tmp_path)
    d = 1.
    first = gl4.LocalMissionGL4.for_config(config())
    cfg = config(irene=True)
    changed = replace(cfg, mission=replace(cfg.mission, launch_year=2027, lifetime_years=2))
    second = gl4.LocalMissionGL4.for_config(changed)

    def synthetic(self, energies, d, edges, halves, workers):
        x = np.asarray(energies)
        result = np.zeros((len(x), len(edges)))
        result[:, 0] = x
        result[:, 2] = x * x
        result[:, -2] = x / 7.
        result[:, -1] = x > 150.
        return result

    monkeypatch.setattr(gl4.Responses, "compute", synthetic)
    used, count = first.prepare_depth(d)
    assert used == 0 and count > 0
    assert first.prepare_depth(d) == (count, 0)
    assert first.kernels == {}
    direct = gl4._build_depth(second.inputs, second.outputs, d, second.engine)
    second._response("ap9", d)
    assert second.prepared.reused > 0 and second.prepared.computed > 0
    assert gl4._encode_depth(second.kernels, d) == gl4._encode_depth(direct, d)
