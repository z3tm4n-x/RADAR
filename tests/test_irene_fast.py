"""Representative-turn mode. No native installation required."""

from dataclasses import replace

import numpy as np
import pytest

from radar.__main__ import main
from radar.calculation_protocol import calculation_protocol_entries
from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE
from radar.core.project import (
    CalculationConfig,
    MethodologyConfig,
    MissionConfig,
    OrbitConfig,
    fast_irene_group,
)
from radar.core.project_snapshot import calculation_config_from_snapshot, calculation_config_snapshot
from radar.erb import ErbModelInput, irene
from radar.erb.irene_fast import clip_brackets, representative_turns
from radar.erb.irene_io import IreneSamples
from radar.erb.output_tables import erb_product_output_tables
from radar.erb.workers import erb_workers
from radar.local_cache import local_cache
from radar.project_io import read_project_file
from scripts.check_irene_grid import fast_acceptable
from scripts.check_irene_turns import _setup, designs_for, schedule


def test_new_cli_project_roundtrip_and_existing_default(tmp_path):
    base = ["--launch-year", "2026", "--lifetime-years", "5"]
    for label, flags in (
        ("fast", ["--irene-fast"]),
        ("default", []),
        ("explicit", ["--irene-full-mission"]),
        ("preview", ["--irene-preview"]),
    ):
        path = tmp_path / (label + ".json")
        assert main(["init", str(path), *base, *flags]) == 0
        cfg = read_project_file(path).calculation_config
        assert cfg.irene_fast == (label in ("fast", "default"))
        assert cfg.irene_full_mission == (label == "explicit")
        if not cfg.irene_fast:
            assert '"irene_fast"' not in path.read_text(encoding="utf-8")
        else:
            assert cfg.irene_fast_group == 4
            old = calculation_config_snapshot(cfg)
            del old["irene_fast_group"]
            restored = calculation_config_from_snapshot(old)
            assert restored.irene_fast_group == 1
            assert calculation_config_snapshot(restored) == old
            for bad in (True, 0, -1, 3, 5, "4"):
                with pytest.raises(ValueError):
                    calculation_config_from_snapshot({**old, "irene_fast_group": bad})
            protocol = {p.parameter: p.value for p in calculation_protocol_entries(cfg)}
            assert "10%" in protocol["Охват времени Mean"]
            assert "IRENE — выборка, уровень 1" in protocol["Сетки миссии"]
            with pytest.raises(ValueError):
                replace(cfg, irene_full_mission=True)
            with pytest.raises(ValueError):
                replace(cfg, mission_grid_v3=False)
            with pytest.raises(ValueError):
                irene.IreneErbModel().calculate(ErbModelInput(cfg))


@pytest.mark.parametrize(
    "initial,switch,fast",
    [
        ("--irene-full-mission", "--irene-fast", True),
        ("--irene-fast", "--irene-full-mission", False),
    ],
)
def test_switch_preserves_original_and_all_other_fields(
    tmp_path, monkeypatch, initial, switch, fast
):
    from radar import project_io

    path = tmp_path / "input.json"
    out = tmp_path / "separate.json"
    assert main(["init", str(path), "--launch-year", "2026", "--lifetime-years", "5", initial]) == 0
    before = path.read_bytes()
    source = read_project_file(path).calculation_config

    def save(path, calculation_config, **kwargs):
        return project_io.save_project_file(path, calculation_config)

    monkeypatch.setattr(project_io, "calculate_and_save_project_file", save)
    assert main(["run", str(path), switch]) != 0
    assert main(["run", str(path), switch, "--output", str(out)]) == 0
    assert main(["run", str(path), switch, "--output", str(out)]) != 0
    assert before == path.read_bytes()
    assert read_project_file(out).calculation_config == replace(
        source, irene_fast=fast, irene_full_mission=not fast, irene_fast_group=4 if fast else 1
    )


@pytest.mark.parametrize("name,count", [("GEO", 128), ("HEO", 128), ("LEO", 512)])
def test_production_turns_and_weights_match_the_experiment(name, count):
    cfg, _, duration = _setup(name)
    sample = representative_turns(cfg.orbit, duration)
    ids, dt, tail, tail_dt = schedule(cfg.orbit, duration)
    selected, _ = designs_for(name, cfg.orbit, duration, ids, True, count)
    if name == "LEO":
        np.testing.assert_array_equal(np.union1d(selected, ids), sample.ids)
        assert len(sample.ids) == 1014 and sample.membership is not None
        mult = np.isin(sample.ids, selected).astype(int) + np.isin(sample.ids, ids).astype(int)
        factor = int(duration // irene._period(cfg.orbit)) / (2 * count)
        np.testing.assert_allclose(
            sample.weights[: -len(tail)].reshape(-1, len(dt)), mult[:, None] * factor * dt
        )
    else:
        np.testing.assert_array_equal(selected, sample.ids)
    assert len(sample.times) == len(dt) * len(sample.ids) + len(tail)
    assert sample.weights.sum() == pytest.approx(duration, abs=1e-6)
    np.testing.assert_allclose(sample.times[-len(tail) :], tail)
    np.testing.assert_allclose(sample.weights[-len(tail) :], tail_dt)


@pytest.mark.parametrize("name", ["GEO", "HEO", "LEO"])
def test_grouped_turns_keep_original_ids_boundaries_and_tail(name):
    cfg, _, duration = _setup(name)
    group = fast_irene_group(cfg.orbit)
    old = representative_turns(cfg.orbit, duration)
    new = representative_turns(cfg.orbit, duration, group=group)
    np.testing.assert_array_equal(old.ids, new.ids)
    _, dt, _, _ = schedule(cfg.orbit, duration)
    # Independent reference: sum adjacent time widths and clip at mission end.
    edges = np.r_[0.0, np.cumsum(dt)]
    start = edges[:-1:group]
    stop = np.r_[start[1:], edges[-1]]
    expected = old.ids[:, None] * irene._period(cfg.orbit) + (start + stop) / 2
    np.testing.assert_allclose(new.times[:expected.size], expected.ravel(), rtol=0, atol=1e-6)
    tail = int(duration // irene._period(cfg.orbit)) * irene._period(cfg.orbit)
    active = tail + start < duration
    left = tail + start[active]
    right = np.minimum(tail + stop[active], duration)
    np.testing.assert_allclose(new.times[expected.size:], (left + right) / 2, rtol=0, atol=1e-6)
    np.testing.assert_allclose(new.weights[expected.size:], right - left, rtol=0, atol=1e-6)
    assert new.weights.sum() == pytest.approx(duration, abs=1e-6)


def test_paired_uses_each_row_once_but_refines_both_winners():
    from radar.erb.irene_fast import TurnSample, paired_midpoints
    from radar.erb.irene_cache import Block

    times = np.arange(1.0, 10.0)
    # Winners of design one and two differ. The shared block wins on a tie
    # with a later row; a shared point must never double the integral.
    sample = TurnSample(np.arange(3), times, np.ones(9), "test", np.repeat([1, 3, 2], 3))
    a = tuple(irene._MissionIntegral((1.0, 2.0), (1.0, 2.0)) for _ in range(2))
    rows = np.array([[0, 1], [9, 0], [1, 1], [1, 2], [4, 7], [1, 3], [2, 1], [8, 7], [0, 2]], float)
    seen = []

    def fake(pos, dt):
        i = np.rint((pos[:, 0] - 61041) * 86400).astype(int) - 1
        seen.extend(i.tolist())
        raw = IreneSamples(rows[i], np.ones(len(i)), np.zeros(len(i), bool), "a" * 64, "b" * 64)
        return tuple(Block.reduce(acc, raw, len(i), dt) for acc in a)

    duration = []
    tracks = paired_midpoints(
        sample, OrbitConfig.circular(400, 51.6), 61041, 2, fake, a, 2, duration
    )
    assert sorted(seen) == list(range(9)) and sum(duration) == 9
    for acc in a:
        np.testing.assert_allclose(acc.fluence, rows.sum(axis=0))
        np.testing.assert_array_equal(acc.peak, [9, 7])
    np.testing.assert_array_equal(tracks[0].triples[:, 1], [2, 5])
    np.testing.assert_array_equal(tracks[2].triples[:, 1], [8, 5])


def test_fast_peaks_never_cross_a_gap():
    b = irene._PeakBrackets(3)
    b.triples[:2] = [[12, 16, 81], [16, 81, np.nan]]
    clip_brackets(b, 10, 103)
    np.testing.assert_allclose(b.triples[:2], [[12, 16, 20], [80, 81, 90]])
    assert np.isnan(b.triples[2]).all()


@pytest.mark.parametrize("altitude,inclination,candidates", [(35786, 0, 1), (400, 51.6, 2)])
def test_fast_parallel_and_cached_probes_do_not_add_fluence(
    monkeypatch, tmp_path, altitude, inclination, candidates
):
    orbit = OrbitConfig.circular(altitude, inclination)
    cfg = CalculationConfig(
        mission=MissionConfig(2026, 1),
        orbit=orbit,
        methodology=MethodologyConfig(profile=DEFAULT_ENGINEERING_PROFILE),
        irene_fast=True,
        irene_fast_group=fast_irene_group(orbit),
        mission_grid_v3=True,
    )

    def fake(p, protons, electrons, **kwargs):
        t = (p[:, 0] - 61041) * 86400
        y = np.where(np.abs(t - 86400.5) < 1e-5, 10.0, 1.0)

        def part(grid):
            return IreneSamples(
                np.broadcast_to(y[:, None], (len(t), len(grid))),
                np.ones(len(t)),
                np.zeros(len(t), bool),
                "a" * 64,
                "b" * 64,
            )

        return part(protons), part(electrons)

    monkeypatch.setattr(irene, "run_irene", fake)
    monkeypatch.setattr(irene, "verify_installation", lambda *a: None)
    model = irene.IreneMissionErbModel()
    with local_cache(tmp_path), erb_workers(6):
        result = model.calculate(ErbModelInput(cfg))
    monkeypatch.setattr(irene, "run_irene", lambda *a, **kw: pytest.fail("Unexpected IRENE call"))
    with local_cache(tmp_path), erb_workers(1):
        assert model.calculate(ErbModelInput(cfg)) == result
    for mean, peak, fluence in (result.spectra[:3], result.spectra[3:]):
        np.testing.assert_allclose(mean.y, 1.0)
        np.testing.assert_allclose(peak.y, 10.0)
        np.testing.assert_allclose(fluence.y, 31557600.0)
        trace = dict(peak.transformation_chain[0].parameters)
        assert trace["irene_peak_candidates_per_channel"] == str(candidates)
    sample = representative_turns(cfg.orbit, 31557600.0, group=cfg.irene_fast_group)
    trace = dict(result.method_metadata)
    assert trace["irene_selected_turns"] == str(len(sample.ids))
    assert trace["irene_fast_group"] == str(4 if candidates == 1 else 2)
    assert trace["irene_total_samples"] == str(len(sample.times))
    assert all("выборке витков" in t.title for t in erb_product_output_tables(result.products))


def test_fast_limit_is_inclusive_and_joint_zero_does_not_count():
    row = dict(
        zero_switches=0,
        integral_switch=False,
        channels=2,
        both_zero=1,
        integral_pct=10.0,
        channel_pct=10.0,
    )
    assert fast_acceptable([row])
    for change in (
        dict(channel_pct=10.0001),
        dict(integral_pct=10.0001),
        dict(both_zero=2),
        dict(integral_switch=True),
        dict(zero_switches=1),
    ):
        assert not fast_acceptable([dict(row, **change)])
