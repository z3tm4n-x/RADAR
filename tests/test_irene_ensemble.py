"""Checks for mission-level statistics, without a local IRENE installation."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import trapezoid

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
from radar.erb import irene_cli as cli, irene_mission as mission
from radar.erb import irene_shielding as transport
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene_ensemble import _Rank, ensemble_report
from radar.erb.irene_io import IreneSamples, IreneScenario


def _config(peak=False):
    cfg = CalculationConfig(
        mission=MissionConfig(2026, 1),
        orbit=OrbitConfig.circular(35786, 0),
        methodology=MethodologyConfig(profile=DEFAULT_ENGINEERING_PROFILE),
        shielding=ShieldingConfig((0.01, 1.0)),
    )
    if not peak:
        return cfg
    return replace(
        cfg,
        assessment_mode=AssessmentMode.PEAK,
        dose_quantity=DoseQuantity.DOSE_RATE,
        dose_unit=Unit.RAD_PER_SECOND,
    )


def test_rank_scale_clamping_and_interpolation():
    # N=40: P95 is 95% of the way from rank 38 to 39, not (N-1)*p.
    assert _Rank.for_percent(95, 40) == _Rank(38, 39, 0.95, None)
    a = np.arange(1.0, 41.0) ** 2
    assert _Rank.for_percent(95, 40).evaluate(a) == pytest.approx(0.05 * 38**2 + 0.95 * 39**2)
    assert _Rank.for_percent(95, 19) == _Rank(19, 19, 0.0, "maximum")
    assert _Rank.for_percent(5, 19) == _Rank(1, 1, 0.0, "minimum")
    assert _Rank.for_percent(50, 19) == _Rank(10, 10, 0.0, None)
    for p in (0, 1, 25, 50, 90, 95, 99, 100):
        rank = _Rank.for_percent(p, 40)
        assert rank.evaluate(a) == pytest.approx(np.percentile(a, p, method="weibull"))


@pytest.mark.parametrize(
    "count,levels",
    [
        (True, (50,)),
        (9, (50,)),
        (1000, (50,)),
        (40, ()),
        (40, (50, 50)),
        (40, (-1,)),
        (40, (101,)),
        (40, (True,)),
        (40, (95.0,)),
    ],
)
def test_bad_request_does_not_run_ensemble(count, levels):
    with pytest.raises(ValueError, match="scenarios|percentiles"):
        ensemble_report(_config(), count, percentiles=levels)


def _data(p, x, y, member):
    # The soft feature is largest in the first scenarios and first
    # time block; later, the hard feature peaks in other scenarios.
    early = p[:, 0] < 61043
    protons = np.zeros((len(p), len(x)))
    electrons = np.zeros((len(p), len(y)))
    electrons[early, 4] = (11 - member) * 20.0
    # Channel widths are 0.25 and 0.5 MeV: full-band pairs (50,5),...,(5,50).
    electrons[~early, 15] = member * 10.0
    protons[:, 4] = member

    def samples(values):
        return IreneSamples(
            values, np.ones(len(p)), np.zeros(len(p), bool), f"{member:064x}", "b" * 64
        )

    return samples(protons), samples(electrons)


def _batch(p, x, y, *, start, last, workers):
    for n in range(start.number, last + 1):
        yield (n, *_data(p, x, y, n))


@pytest.fixture
def two_blocks(monkeypatch):
    weights = ERB_SECONDS_PER_YEAR * np.array([0.25, 0.75])
    grid = np.array([[61042.0, 1.0, 2.0, 3.0], [61043.0, 4.0, 5.0, 6.0]])
    blocks = [mission.MissionBlock(grid[i : i + 1], weights[i : i + 1]) for i in range(2)]
    monkeypatch.setattr(mission, "mission_blocks", lambda *a, **kw: blocks)
    monkeypatch.setattr(mission, "run_irene_batch", _batch)
    monkeypatch.setattr(
        mission, "run_irene", lambda p, x, y, *, scenario, workers: _data(p, x, y, scenario.number)
    )
    return grid, weights


@pytest.mark.parametrize("peak", [False, True])
def test_mission_first_then_percentile_even_behind_al(peak, two_blocks):
    cfg = _config(peak)
    r = ensemble_report(cfg, 10, percentiles=(0, 50, 90, 95, 100))
    assert r["samples"] == 2 and r["status"] == "INCOMPLETE"
    assert [m["scenario"] for m in r["members"]] == list(range(1, 11))
    assert r["ranks"]["P95"]["endpoint"] == "maximum"
    assert r["ranks"]["P50"]["weight"] == 0.5
    assert "scenario" not in r and "max_simultaneous_full_band" not in r
    q = r["incident"]["AE9"]
    p, w = two_blocks
    y = np.stack([_data(p, *mission.KNOTS.values(), i)[1].flux for i in range(1, 11)])
    bands = trapezoid(y, x=mission.KNOTS["AE9"], axis=2)
    integrals = bands.max(1) if peak else bands @ w
    key = "flux_per_cm2_s" if peak else "fluence_per_cm2"
    assert q["scenario_" + key] == pytest.approx(integrals)
    assert q["percentiles"]["P50"][key] == pytest.approx(np.median(integrals))
    assert q["percentiles"]["P95"][key] == pytest.approx(max(integrals))
    if peak:
        assert q["scenario_peak_mjd"] == list(p[bands.argmax(1), 0])
        assert q["percentiles"]["P50"][key] == 40
        assert np.median(bands, axis=0).max() == 27.5

    # A thin shield admits the soft group, while the thick one does not.
    # Check every scalar, not just the median or the largest scenario.
    tables = transport.load_normative_shielding_tables(include_hze=False)
    for layer in r["shielding"]["layers"]:
        d = layer["al_g_cm2"]
        a = layer["AE9"]
        assert a["energy_mev"][0] < mission.KNOTS["AE9"][0]
        individual = []
        for i in range(1, 11):
            member = mission.scenario_report(
                replace(cfg, shielding=ShieldingConfig((d,))), i, include_shielding=False
            )
            k = "envelope_per_cm2_s_mev" if peak else "fluence_per_cm2_mev"
            assert member[k]["AE9"] == pytest.approx(y[i - 1].max(0) if peak else w @ y[i - 1])
            rows = y[i - 1] if peak else (w @ y[i - 1])[None, :]
            direct = [
                transport.calculate_erb_electron_shielding_spectrum(
                    spectrum=transport.incident_spectrum("AE9", row, peak=peak, seconds=w.sum()),
                    tables=tables,
                    thickness_g_cm2=d,
                ).primary
                for row in rows
            ]
            individual.append(max(np.diff(z.bin_edges) @ z.y for z in direct))
        np.testing.assert_allclose(a["scenario_" + key], individual, rtol=1.0e-12)
        mid = a["percentiles"]["P50"]
        assert mid[key] == pytest.approx(np.median(individual))
        lower, upper = mid["integral_bracket_scenarios"]
        assert mid[key] == pytest.approx((individual[lower - 1] + individual[upper - 1]) / 2)
        assert "mjd" not in mid and "geo_km" not in mid
        if peak:
            assert "total" not in mid and "scenario_peak_mjd" in a
        else:
            assert "total" in mid and "scenario_peak_mjd" not in a


@pytest.mark.parametrize("kind", ["missing", "extra", "duplicated"])
def test_failed_member_invalidates_ensemble(monkeypatch, two_blocks, kind):
    def broken(*args, **kw):
        items = list(_batch(*args, **kw))
        if kind == "missing":
            return items[:-1]
        if kind == "extra":
            return [*items, items[-1]]
        return [items[0], items[0], *items[2:]]

    monkeypatch.setattr(mission, "run_irene_batch", broken)
    with pytest.raises(ValueError):
        ensemble_report(_config(), 10, include_shielding=False)


def test_no_ost_or_sparse_peaks():
    with pytest.raises(ValueError, match="engineering"):
        ensemble_report(replace(_config(), methodology=MethodologyConfig()), 40)
    with pytest.raises(ValueError, match="complete mission"):
        ensemble_report(_config(True), 40, sample_turns=16)


@pytest.mark.parametrize("peak", [False, True])
def test_stability_keeps_band_separate_and_preserves_report(two_blocks, monkeypatch, peak):
    seen = []

    def batch(p, x, y, *, start, last, workers):
        seen.append((start.number, last))
        for n in range(1, last + 1):
            member = n % 10 + 1 if n <= 20 else 9
            yield n, *_data(p, x, y, member)

    monkeypatch.setattr(mission, "run_irene_batch", batch)
    cfg = _config(peak)
    result = ensemble_report(cfg, 40, check_convergence=True)
    assert seen == [(1, 40), (1, 40)]  # once per time block
    details = result.pop("ensemble_stability")
    assert details["scenario_ranges_inclusive"]["second_half"] == (21, 40)
    assert details["ranks"]["quarter"]["P95"]["endpoint"] == "maximum"
    assert details["ranks"]["full"] == result["ranks"]
    assert result["convergence"] == "not_certified"

    for row in [result["incident"], *result["shielding"]["layers"]]:
        for name in mission.KNOTS:
            data = row[name]
            stability = data.pop("stability")
            key = "flux_per_cm2_s" if peak else "fluence_per_cm2"
            samples = data["scenario_" + key]
            q = stability["percentiles"]["P50"]
            values = q["integral_by_group"]
            assert list(values.values()) == pytest.approx(
                [np.median(part) for part in (samples[:10], samples[:20], samples[20:], samples)]
            )
            assert values["full"] == data["percentiles"]["P50"][key]
            if values["full"]:
                assert q["disjoint_halves"]["integral"]["percent"] == pytest.approx(
                    100
                    * abs(np.median(samples[:20]) - np.median(samples[20:]))
                    / np.median(samples)
                )
            else:
                assert q["half_vs_full"]["integral"] == {"percent": None, "reason": "both_zero"}
    assert result == ensemble_report(cfg, 40)


@pytest.mark.parametrize("peak", [False, True])
def test_spectral_stability_on_nodes_and_bins(peak, two_blocks, monkeypatch):
    def batch(p, x, y, *, start, last, workers):
        for n in range(1, last + 1):
            # At the two extremes the soft and hard electron channels swap.
            yield n, *_data(p, x, y, 1 if n <= 20 else 10)

    monkeypatch.setattr(mission, "run_irene_batch", batch)
    cfg = _config(peak)
    result = ensemble_report(cfg, 40, check_convergence=True)
    left, right = (mission.scenario_report(cfg, n) for n in (1, 10))
    for i, row in enumerate([result["incident"], *result["shielding"]["layers"]]):
        data = row["AE9"]
        stability = data["stability"]
        key = stability["spectrum_key"]

        def spectrum(report):
            if i == 0:
                return np.array(report[key]["AE9"])
            return np.array(report["shielding"]["layers"][i - 1]["AE9"][key])

        def area(y):
            if i == 0:
                return trapezoid(y, x=data["energy_mev"])
            return y @ np.diff(data["bin_edges_mev"])

        a, b = spectrum(left), spectrum(right)
        expected = 100 * area(abs(a - b)) / area((a + b) / 2)
        q = stability["percentiles"]["P50"]
        assert q["disjoint_halves"]["spectrum_l1"]["percent"] == pytest.approx(expected)
        assert q["half_vs_full"]["spectrum_l1"]["percent"] == pytest.approx(expected / 2)
        if i == 0 and peak:
            assert q["disjoint_halves"]["integral"]["percent"] == pytest.approx(0)
            assert expected > 100


def test_native_batches_bound_disk_and_do_not_restart_epoch(monkeypatch, tmp_path):
    p = np.array([[61042.0, 1.0, 2.0, 3.0]])
    calls = []
    timeouts = []

    def execute(argv, **kwargs):
        config = (kwargs["cwd"] / argv[-1]).read_text("ascii")
        assert "MCEpoch: 61041.000000000000" in config
        assert "Aggregate" not in config and "Percentile" not in config
        assert (kwargs["cwd"] / "points.csv").exists()
        calls.append(next(line for line in config.splitlines() if line.startswith("FluxOut:")))
        timeouts.append(kwargs["timeout"])
        return SimpleNamespace(returncode=0, stdout=b"Progress = 100 Completed processing")

    monkeypatch.setattr(cli, "_validate_request", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(cli, "_database_path", lambda *a: "modelData")
    monkeypatch.setattr(cli.subprocess, "run", execute)
    monkeypatch.setattr(cli, "read_irene_samples", lambda *a, **kw: kw["scenario"].number)
    it = cli.run_irene_batch(
        p,
        *mission.KNOTS.values(),
        start=IreneScenario("MonteCarlo", 5, 61041.0),
        last=45,
        workers=1,
    )
    assert list(it) == [(i, i, i) for i in range(5, 46)]
    assert calls == ["FluxOut: MonteCarlo, 5-44"] * 2 + ["FluxOut: MonteCarlo, 45"] * 2
    assert timeouts[0] > timeouts[2] and timeouts[1] > timeouts[3]

    def missing(*a, **kw):
        if kw["scenario"].number == 6:
            raise FileNotFoundError("missing #6")
        return 5

    monkeypatch.setattr(cli, "read_irene_samples", missing)
    with pytest.raises(cli.IreneError, match="missing #6"):
        list(
            cli.run_irene_batch(
                p, *mission.KNOTS.values(), start=IreneScenario("MonteCarlo", 5, 61041.0), last=6
            )
        )


@pytest.mark.parametrize("peak", [False, True])
def test_control_turns_are_not_a_mission_estimate(peak, monkeypatch):
    seen = []

    def batch(p, x, y, *, start, last, workers):
        seen.append((start, len(p)))
        # Hold the fixture at its early, constant 50 / (cm² s) value even
        # beyond MJD 61043 so only the time weights are under test here.
        fixed = p.copy()
        fixed[:, 0] = 61041.0
        for n in range(1, last + 1):
            yield n, *_data(fixed, x, y, 1)

    monkeypatch.setattr(mission, "run_irene_batch", batch)
    cfg = _config(peak)
    for turns in (0, True, 400):
        with pytest.raises(ValueError, match="control turns"):
            ensemble_report(cfg, 40, check_convergence=True, control_turns=turns)
    with pytest.raises(ValueError, match="without sampling"):
        ensemble_report(cfg, 40, check_convergence=True, control_turns=4, sample_turns=2)
    assert not seen
    r = ensemble_report(cfg, 40, check_convergence=True, control_turns=4, include_shielding=False)
    assert len(seen) == 1 and seen[0][1] == 4 * len(mission.cell_widths(cfg.orbit))
    assert r["time_sampling"] == "initial_control_window"
    assert r["complete_turns"] == 4 and r["project_lifetime_years"] == 1
    assert "not a mission estimate" in r["scope"] and "mission" not in r["statistic"]
    duration = 4 * mission._period(cfg.orbit)
    assert r["duration_s"] == pytest.approx(duration)
    assert r["quadrature_weight_sum_s"] == pytest.approx(duration)
    key = "flux_per_cm2_s" if peak else "fluence_per_cm2"
    assert r["incident"]["AE9"]["percentiles"]["P50"][key] == pytest.approx(
        50 if peak else 50 * duration
    )


def test_nonzero_half_with_zero_pooled_percentile(two_blocks, monkeypatch):
    def batch(p, x, y, *, start, last, workers):
        for n in range(1, last + 1):
            proton, electron = _data(p, x, y, 1)
            if n > 11:
                proton.flux.fill(0)
            yield n, proton, electron

    monkeypatch.setattr(mission, "run_irene_batch", batch)
    r = ensemble_report(_config(True), 40, check_convergence=True, include_shielding=False)
    q = r["incident"]["AP9"]["stability"]["percentiles"]["P50"]
    assert q["integral_by_group"]["first_half"] > 0
    for metric in ("integral", "spectrum_l1"):
        assert q["half_vs_full"][metric] == {"percent": None, "reason": "zero_reference"}


def test_ensemble_command_and_summary_are_exclusive(two_blocks, tmp_path, monkeypatch, capsys):
    project = tmp_path / "year.json"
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
                "1",
                "--assessment-mode",
                "peak",
            ]
        )
        == 0
    )
    before = project.read_bytes()
    path = tmp_path / "ensemble.json"
    args = ["irene", str(project), "--incident-only", "--output", str(path)]
    with pytest.raises(SystemExit):
        main([*args, "--scenario", "3", "--scenarios", "40"])
    assert main([*args, "--scenario", "3", "--percentiles", "50"]) == 1
    assert main([*args, "--scenario", "3", "--check-convergence"]) == 1
    assert main([*args, "--scenarios", "40", "--control-turns", "4"]) == 1
    for bad in ("20", "42"):
        assert main([*args, "--scenarios", bad, "--check-convergence"]) == 1
    assert not path.exists()
    assert main([*args, "--scenarios", "40", "--percentiles", "50", "95", "99"]) == 0
    assert "P99" in capsys.readouterr().out
    data = path.read_bytes()
    r = json.loads(data)
    assert r["scenario_count"] == 40 and r["mode"] == "MonteCarlo"
    assert r["ranks"]["P99"]["endpoint"] == "maximum"
    assert r["ranks"]["P95"]["endpoint"] is None
    assert "shielding" not in r and r["time_sampling"] == "all_cells"
    assert main([*args, "--scenarios", "40"]) == 1 and path.read_bytes() == data
    assert project.read_bytes() == before
    checked = tmp_path / "checked.json"
    assert main([*args[:-1], str(checked), "--scenarios", "40", "--check-convergence"]) == 0
    assert "stability" in json.loads(checked.read_bytes())["incident"]["AP9"]
    output = capsys.readouterr().out
    assert "P95: N/2 и N:" in output and "две половины" in output and "спектр L1" in output

    def missing(*a, **kw):
        yield next(_batch(*a, **kw))
        raise cli.IreneError("incomplete")

    monkeypatch.setattr(mission, "run_irene_batch", missing)
    incomplete = tmp_path / "incomplete.json"
    assert main([*args[:-1], str(incomplete), "--scenarios", "10"]) == 1
    assert not incomplete.exists()
