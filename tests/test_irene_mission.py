"""Offline checks for the IRENE mission time operator and CLI."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from radar.__main__ import main
from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.types import AssessmentMode, DoseQuantity
from radar.core.units import Unit
from radar.erb import irene_cli, irene_mission as mission
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene import _period
from radar.erb.irene_io import IreneSamples, IreneScenario, read_irene_samples
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS
from scripts.check_irene_windows import turn_ladder


def cfg(peak=False):
    project = CalculationConfig(
        mission=MissionConfig(2026, 5),
        orbit=OrbitConfig.circular(35786, 0),
        methodology=MethodologyConfig(profile=DEFAULT_ENGINEERING_PROFILE),
    )
    if peak:
        return replace(
            project,
            assessment_mode=AssessmentMode.PEAK,
            dose_quantity=DoseQuantity.DOSE_RATE,
            dose_unit=Unit.RAD_PER_SECOND,
        )
    return project


@pytest.mark.parametrize("case", STAGE4_REFERENCE_SCENARIOS)
def test_complete_nested_draw_and_duration(case):
    complete = int(5 * ERB_SECONDS_PER_YEAR // _period(case.orbit))
    ids, mask = mission.turn_design(complete, 512)
    assert len(set(ids)) == 512 and min(ids) >= 0 and max(ids) < complete
    for n in (16, 32, 64, 128, 256, 512):
        a, b = mission.turn_design(complete, n)
        assert np.array_equal(a, ids[:n]) and np.array_equal(b, mask[:n])
        assert b.sum() == n // 2
    for n in (True, 0, 1, 7, 32768):
        with pytest.raises(ValueError):
            mission.turn_design(complete, n)


@pytest.mark.parametrize("case", STAGE4_REFERENCE_SCENARIOS)
def test_block_boundaries_and_partial_orbit(case):
    orbit = case.orbit
    period = _period(orbit)
    span = 2.1234 * period

    def grid(n):
        blocks = list(mission.mission_blocks(orbit, 61041.0, span, block_rows=n))
        assert all(len(b.positions) <= n for b in blocks)
        return np.vstack([b.positions for b in blocks]), np.concatenate([b.seconds for b in blocks])

    p, w = grid(13)
    big, weights = grid(10000)
    np.testing.assert_array_equal(p, big)
    np.testing.assert_array_equal(w, weights)
    assert np.all(w > 0) and sum(w) == pytest.approx(span)
    np.testing.assert_allclose(
        (p[:, 0] - 61041.0) * 86400, w.cumsum() - w / 2, atol=1.0e-6, rtol=0.0
    )
    assert p[-1, 0] < 61041.0 + span / 86400


def test_scenario_names_and_epoch_limits(tmp_path):
    for m, n, t in [
        ("Mean", 1, None),
        ("Perturbed", True, None),
        ("MonteCarlo", 1, None),
        ("Perturbed", 0, None),
        ("Perturbed", 1000, None),
        ("Perturbed", 7, 61041.0),
        ("MonteCarlo", 1, float("nan")),
    ]:
        with pytest.raises(ValueError):
            IreneScenario(m, n, t)
    assert IreneScenario("Perturbed", 7).flux_suffix == "pert_flux_007"
    mc = IreneScenario("MonteCarlo", 999, 61041.0)
    assert mc.flux_suffix == "mc_flux_999"
    with pytest.raises(FileNotFoundError, match="AP9_out_mc_flux_999"):
        read_irene_samples(tmp_path, "AP9", np.ones((1, 4)), (1.0, 2.0), scenario=mc)


def fake_run(positions, p, e, *, scenario):
    def one(x):
        y = np.full((len(positions), len(x)), 2.0)
        if scenario.mode == "MonteCarlo":
            y[0, 0] = 100.0
            y[-1, -1] = 10.0
        return IreneSamples(y, np.ones(len(y)), np.zeros(len(y), bool), "a" * 64, "b" * 64)

    return one(p), one(e)


def test_sampling_scales_only_complete_turns_and_never_extends_tail(monkeypatch):
    monkeypatch.setattr(mission, "run_irene", fake_run)
    o = cfg().orbit
    year = ERB_SECONDS_PER_YEAR
    sparse = mission.scenario_report(cfg(), 2, sample_turns=32)
    full = mission.scenario_report(cfg(), 2)
    assert sparse["mode"] == "Perturbed" and full["samples"] > sparse["samples"]
    for result in (full, sparse):
        for v in result["fluence_per_cm2_mev"].values():
            np.testing.assert_allclose(v, 2 * 5 * year, rtol=1.0e-12)
    last = list(mission.mission_blocks(o, 61041.0, 5 * year, sample_turns=32))[-1]
    sel = (last.positions[:, 0] - 61041.0) * 86400 > int(5 * year // _period(o)) * _period(o)
    assert sum(last.seconds[sel]) == pytest.approx((5 * year) % _period(o))
    with pytest.raises(ValueError, match="engineering"):
        mission.scenario_report(replace(cfg(), methodology=MethodologyConfig()), 2)


def test_peak_is_simultaneous_and_prohibits_sparse_sampling(monkeypatch):
    monkeypatch.setattr(mission, "run_irene", fake_run)
    with pytest.raises(ValueError, match="complete mission"):
        mission.scenario_report(cfg(True), 1, sample_turns=32)
    r = mission.scenario_report(cfg(True), 1)
    assert r["mode"] == "MonteCarlo"
    for s in mission.KNOTS:
        assert r["envelope_per_cm2_s_mev"][s][0] == 100.0
        row = r["max_simultaneous_full_band"][s]["spectrum"]
        assert row[0] == 2.0 and row[-1] == 10.0
        assert "fluence_per_cm2_mev" not in r


def test_ladder_restores_turn_order_and_excludes_partial_turn():
    o = cfg().orbit
    period = _period(o)

    def timeline(p):
        turn = np.floor((p[:, 0] - 61041.0) * 86400 / period)
        return {s: np.repeat(turn[:, None], len(x), axis=1) for s, x in mission.KNOTS.items()}

    result = turn_ladder(o, 32, [], query=timeline)
    ids = np.asarray(result["turns"])
    bmask = np.asarray(result["group_b"])
    for s, x in mission.KNOTS.items():
        a, b = result[s]
        span = x[-1] - x[0]
        assert a["integrals"] == pytest.approx([span * ids[:16].mean()])
        assert a["doubling_pct"] is None
        assert b["integrals"] == pytest.approx([span * ids.mean()])
        assert b["b"] == pytest.approx([span * ids[bmask].mean()])
    with pytest.raises(ValueError, match="timeline"):
        turn_ladder(o, 32, [], query=lambda p: timeline(p[1:]))


def test_mc_passes_epoch_and_id_to_native_cli_and_reader(tmp_path, monkeypatch):
    scenario = IreneScenario("MonteCarlo", 7, 61041.0)
    monkeypatch.setattr(
        irene_cli.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=b"Progress = 100 Completed processing"
        ),
    )
    monkeypatch.setattr(irene_cli, "read_irene_samples", lambda *a, **kw: kw["scenario"])
    p = np.array([[61800.0, 1.0, 2.0, 3.0]])
    assert (
        irene_cli._run_one(tmp_path, tmp_path, p, "AP9", (1.0, 2.0), scenario=scenario) == scenario
    )
    lines = (tmp_path / "AP9.txt").read_text(encoding="ascii").splitlines()
    assert "FluxOut: MonteCarlo, 7" in lines and "MCEpoch: 61041.000000000000" in lines
    with pytest.raises(ValueError, match="MCEpoch"):
        irene_cli._run_one(
            tmp_path, tmp_path, p, "AP9", (1.0, 2.0), scenario=replace(scenario, epoch_mjd=62000.0)
        )


def test_irene_command_protects_project_and_previous_results(monkeypatch, tmp_path):
    project = tmp_path / "case.json"
    output = tmp_path / "scenario.json"
    assert (
        main(
            [
                "init",
                str(project),
                "--profile",
                "engineering",
                "--orbit",
                "circular",
                "--altitude-km",
                "35786",
                "--inclination-deg",
                "0",
                "--launch-year",
                "2026",
                "--lifetime-years",
                "5",
                "--assessment-mode",
                "cumulative",
            ]
        )
        == 0
    )
    before = project.read_bytes()
    monkeypatch.setattr(mission, "run_irene", fake_run)
    args = ["irene", str(project), "--scenario", "3", "--sample-turns", "32", "--output"]
    assert main([*args, str(output)]) == 0
    saved = output.read_bytes()
    assert main([*args, str(output)]) == 1 and output.read_bytes() == saved
    assert main([*args, str(project)]) == 1 and project.read_bytes() == before
