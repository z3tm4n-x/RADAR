"""Offline checks for the IRENE mission time operator and CLI."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from radar.__main__ import main
from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE
from radar.core.project import (
    CalculationConfig,
    MethodologyConfig,
    MissionConfig,
    OrbitConfig,
    ShieldingConfig,
)
from radar.core.types import AssessmentMode, DoseQuantity
from radar.core.units import Unit
from radar.erb import irene_cli, irene_mission as mission, irene_shielding as transport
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


def fake_run(positions, p, e, *, scenario, workers=None):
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
    sparse = mission.scenario_report(cfg(), 2, sample_turns=32, include_shielding=False)
    full = mission.scenario_report(cfg(), 2, include_shielding=False)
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
    r = mission.scenario_report(cfg(True), 1, include_shielding=False)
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
                "--shield-thickness",
                "0.1",
            ]
        )
        == 0
    )
    before = project.read_bytes()

    def stub(*args, **kwargs):
        protons, electrons = fake_run(*args, **kwargs)
        protons.flux[:, 5:] = 0.0
        return protons, electrons

    monkeypatch.setattr(mission, "run_irene", stub)
    args = ["irene", str(project), "--scenario", "3", "--sample-turns", "32", "--output"]
    assert main([*args, str(output)]) == 0
    saved = output.read_bytes()
    result = json.loads(saved)
    (layer,) = result["shielding"]["layers"]
    assert layer["al_g_cm2"] == 0.1 and result["status"] == "INCOMPLETE"
    assert layer["AE9"]["fluence_per_cm2"] > 0
    raw = tmp_path / "incident.json"
    assert main([*args, str(raw), "--incident-only"]) == 0
    incident = json.loads(raw.read_bytes())
    assert "shielding" not in incident
    assert incident["fluence_per_cm2_mev"] == result["fluence_per_cm2_mev"]
    assert main([*args, str(output)]) == 1 and output.read_bytes() == saved
    assert main([*args, str(project)]) == 1 and project.read_bytes() == before


def _two_times(monkeypatch, peak):
    """Two distinct spectra in separate blocks with unequal time weights."""
    c = replace(cfg(peak), shielding=ShieldingConfig((10.0, 0.01, 1.0)))
    seconds = c.mission.lifetime_years * ERB_SECONDS_PER_YEAR
    electrons = np.zeros((2, len(mission.KNOTS["AE9"])))
    electrons[0, 4] = 100.0  # intense, soft
    electrons[1, 15] = 3.0  # weak, penetrating
    positions = np.array([[61042.0, 1.0, 2.0, 3.0], [61043.0, 4.0, 5.0, 6.0]])
    weights = np.array([seconds / 4, 3 * seconds / 4])
    blocks = [mission.MissionBlock(positions[i : i + 1], weights[i : i + 1]) for i in range(2)]

    def stub(p, x, y, *, scenario, workers):
        a, b = fake_run(p, x, y, scenario=scenario)
        i = int(p[0, 0] - 61042)
        return replace(a, flux=np.zeros_like(a.flux)), replace(b, flux=electrons[[i]])

    monkeypatch.setattr(mission, "run_irene", stub)
    monkeypatch.setattr(mission, "mission_blocks", lambda *a, **k: blocks)
    report = mission.scenario_report(c, 1)
    assert report["status"] == "INCOMPLETE"
    layers = report["shielding"]["layers"]
    assert [layer["al_g_cm2"] for layer in layers] == [0.01, 1.0, 10.0]
    return layers, electrons, weights


def test_peak_is_found_after_shielding_in_each_layer(monkeypatch):
    layers, electrons, weights = _two_times(monkeypatch, True)
    tables = transport.load_normative_shielding_tables(include_hze=False)
    for i, layer in enumerate(layers[:2]):
        e = layer["AE9"]
        assert e["mjd"] == 61042.0 + i
        assert e["incident_at_peak_per_cm2_s_mev"] == electrons[i].tolist()
        assert e["geo_km"] == ([1, 2, 3] if i == 0 else [4, 5, 6])
        assert e["energy_mev"][0] < mission.KNOTS["AE9"][0]
        direct = [
            transport.calculate_erb_electron_shielding_spectrum(
                spectrum=transport.incident_spectrum("AE9", row, peak=True, seconds=weights.sum()),
                tables=tables,
                thickness_g_cm2=layer["al_g_cm2"],
            ).primary
            for row in electrons
        ]
        np.testing.assert_allclose(e["total"], direct[i].y, rtol=1e-12)
        np.testing.assert_allclose(
            e["envelope_per_cm2_s_mev"], np.maximum(direct[0].y, direct[1].y)
        )
        assert e["flux_per_cm2_s"] == pytest.approx(np.diff(direct[i].bin_edges) @ direct[i].y)
        assert e["bin_average_unit"] == "1/(cm2 s MeV)"
    thin = layers[0]["AE9"]
    assert np.diff(thin["bin_edges_mev"]) @ thin["envelope_per_cm2_s_mev"] > thin["flux_per_cm2_s"]
    for zero in (layers[0]["AP9"], layers[2]["AE9"]):
        assert zero["flux_per_cm2_s"] == 0 and not any(zero["total"])
        assert zero["mjd"] is None and zero["geo_km"] is None
        assert zero["incident_at_peak_per_cm2_s_mev"] is None


def test_cumulative_transport_applies_time_weights_once(monkeypatch):
    layers, electrons, weights = _two_times(monkeypatch, False)
    tables = transport.load_normative_shielding_tables(include_hze=False)
    layer = layers[0]
    e = layer["AE9"]
    expected = transport.calculate_erb_electron_shielding_spectrum(
        spectrum=transport.incident_spectrum(
            "AE9", weights @ electrons, peak=False, seconds=weights.sum()
        ),
        tables=tables,
        thickness_g_cm2=layer["al_g_cm2"],
    ).primary
    assert e["bin_average_unit"] == "1/(cm2 MeV)"
    assert e["fluence_per_cm2"] == pytest.approx(np.diff(expected.bin_edges) @ expected.y)
    np.testing.assert_allclose(e["total"], expected.y, rtol=1e-12)
    assert "mjd" not in e and "envelope_per_cm2_s_mev" not in e
    assert layer["AP9"]["fluence_per_cm2"] == 0


def test_ap9_peak_matches_direct_transport_with_changing_support():
    tables = transport.load_normative_shielding_tables(include_hze=False)
    shield = transport._Transfer("AP9", 0.01, tables, 100.0)
    rows = np.zeros((3, len(mission.KNOTS["AP9"])))
    rows[0, 4] = 2
    rows[1, 5] = 1
    rows[1, 1] = 100
    rows[2] = rows[1]
    p = np.array([[61042, 0, 0, 1], [61043, 0, 1, 0], [61044, 1, 0, 0]])
    shield.observe(rows[:2], p[:2])
    shield.observe(rows[2:], p[2:])
    result = shield.report()
    assert result["mjd"] == 61043  # first of two equal maxima
    assert result["incident_at_peak_per_cm2_s_mev"] == rows[1].tolist()
    reason = transport.secondary.PROTON_AL_SECONDARY_PARTITION_BUDGET_REASON
    assert result["depth_budget_exceeded"] == (reason in result["incomplete_reasons"])
    direct = transport.calculate_erb_proton_shielding_spectrum(
        spectrum=transport.incident_spectrum("AP9", rows[1], peak=True, seconds=100.0),
        tables=tables,
        thickness_g_cm2=0.01,
    )
    assert sum(direct.secondary.y) > 0
    assert result["bin_edges_mev"] == list(direct.total.bin_edges)
    for key in ("primary_survived", "secondary", "total"):
        np.testing.assert_allclose(result[key], getattr(direct, key).y, rtol=1e-11)
    assert result["flux_per_cm2_s"] == pytest.approx(
        np.diff(direct.total.bin_edges) @ direct.total.y, rel=1e-12, abs=0
    )
