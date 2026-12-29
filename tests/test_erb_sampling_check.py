"""Exercise the reproducible ERB ladder without running the large numerical campaign."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from radar.core.types import AssessmentMode, Particle, RadiationProductKind
from radar.erb.model import ErbModelInput, OstErbModel
from scripts import check_erb_sampling as check


@pytest.mark.parametrize("name", ["AE8/AP8", "AE9/AP9"])
def test_engineering_grid_keeps_mode_units_and_refines_the_correct_axis(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from radar.erb import irene, mcilwain
    from radar.erb.irbem import GSFC70, JC60, map_track
    from radar.erb.irene_io import IreneSamples

    counts = []

    def trace(samples):
        counts.append(len(samples))
        shell = np.full(len(samples), 2.)
        shell[0] = np.nan  # Stable numbers are not proof of full support.
        return tuple(map_track(f, shell, np.full(len(samples), 4000.)) for f in (JC60, GSFC70))

    def evaluate(positions, proton, electron, *, home):
        n = len(positions)
        counts.append(n)

        def result(grid):
            return IreneSamples(np.zeros((n, len(grid))), np.full(n, 2.), np.zeros(n, bool),
                                "a" * 64, "b" * 64)

        return result(proton), result(electron)

    monkeypatch.setattr(mcilwain, "historical_tracks", trace)
    monkeypatch.setattr(mcilwain, "historical_peak_track", lambda samples: trace(samples)[0])
    monkeypatch.setattr(irene, "run_irene", evaluate)
    monkeypatch.setattr(irene, "irene_steps", lambda orbit: 100)
    monkeypatch.setattr(check, "irene_steps", irene.irene_steps)
    path = tmp_path / "engineering.json"
    check.main(["--output", str(path), "--orbit", "GEO", "--erb-model", name])
    if name == "AE8/AP8":
        # Circular GEO: four seeds per distinct longitude. The missing
        # point has two adjacent edges, including the periodic seam.
        assert counts == [576, *([2] * 6), 1152, *([2] * 6)]
    else:
        assert counts == [1000, 2000]
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert not payload["normative_export_allowed"]
    case = payload["cases"]["GEO"]
    if name == "AE8/AP8":
        assert case["runs"]["base"]["metadata"]["radbelt_grid"] == "ring:588"
        assert case["runs"]["double"]["metadata"]["radbelt_grid"] == "ring:1164"
    assert len(case["comparisons"]) == 4
    assert all(c["below_one_percent"] is None for c in case["comparisons"].values())
    assert case["runs"]["base"]["spectra"]["electron maximum_flux"]["unit"] != (
        case["runs"]["base"]["spectra"]["electron mission_fluence"]["unit"]
    )


def test_peak_support_reports_partial_shell_even_just_outside_the_table() -> None:
    locations: list[list[float] | None] = [None] * 20
    locations[9] = [0., 0., 1.333038, 1.567019]
    locations[19] = [0., 0., 2.774643, 8.487669]
    proton, electron = check.peak_support(OstErbModel(), locations)
    assert proton["energy_mev"] == 300 and not proton["fully_supported"]
    assert proton["outside_shells"] == [{"l_shell": 1.3, "max_b_over_b0": 1.567}]
    assert electron["energy_mev"] == 6.5 and electron["fully_supported"]
    with pytest.raises(ValueError):
        check.peak_support(OstErbModel(), locations[:-1])


def test_peak_support_uses_exact_rows_and_alternate_or_unavailable_triples() -> None:
    locations: list[list[float] | None] = [None] * 20
    locations[0] = [0., 0., 1.3, 1.56]
    locations[10] = [0., 0., 9.5, 2.]
    locations[11] = [0., 0., 11., 2.]
    exact, alternate, missing = check.peak_support(OstErbModel(), locations)
    assert exact["fully_supported"] and exact["selected_shells"] == [1.3]
    assert not exact["outside_shells"]
    assert alternate["fully_supported"] and alternate["selected_shells"] == [8., 9., 10.]
    assert not missing["fully_supported"] and not missing["selected_shells"]
    assert not missing["outside_shells"]  # L=11 has two rows, both bracketing the query.


def test_compare_preserves_support_gaps_and_fails_exact_threshold() -> None:
    coarse = {"x": (1, 2, 3, 4), "y": (0, 0, 99, 2), "integral": 99, "support_complete": True}
    fine = {"x": (1, 2, 3, 4), "y": (0, 3, 100, 0), "integral": 100, "support_complete": True}
    result = check.compare(coarse, fine)
    assert result["integral_percent"] == 1
    assert result["max_node_percent"] == 100
    assert result["worst_energy_mev"] == 2
    assert result["both_zero_mev"] == [1]
    assert result["zero_transitions_mev"] == [2, 4]
    assert result["failed_energies_mev"] == [2, 3, 4]
    assert not result["below_one_percent"]
    assert check.compare(fine, fine)["below_one_percent"]
    assert not check.compare({**fine, "integral": 99}, fine)["below_one_percent"]
    assert not check.compare({**fine, "y": (0, 3, 101, 0)}, fine)["below_one_percent"]
    zeros = {"x": (1, 2), "y": (0, 0), "integral": 0, "support_complete": True}
    empty = check.compare(zeros, zeros)
    assert empty["max_node_percent"] is empty["integral_percent"] is None
    assert empty["below_one_percent"] is False
    lost = check.compare({**zeros, "y": (1, 0), "integral": 0.5}, zeros)
    assert lost["integral_zero_transition"] and lost["zero_transitions_mev"] == [1]
    assert lost["integral_percent"] is None and not lost["below_one_percent"]
    for bad in ({"x": (1, 2)}, {"y": (1,)}, {"unit": "other"}, {"integral": float("nan")}):
        with pytest.raises(ValueError):
            check.compare({**fine, **bad}, fine)


def test_no_convergence_verdict_for_unavailable_or_unknown_support() -> None:
    numeric = {"x": (1, 2), "y": (1, 1), "integral": 1}
    complete = {**numeric, "support_complete": True}
    partial = {**numeric, "support_complete": False}
    for left, right in ((complete, partial), (partial, complete), (partial, partial),
                        (complete, numeric)):
        delta = check.compare(left, right)
        assert delta["integral_percent"] == delta["max_node_percent"] == 0
        assert delta["below_one_percent"] is None


@pytest.mark.parametrize(("names", "fraction"), [
    (("HEO",), 0.0), (("GEO",), 1.0), (("LEO", "GEO", "HEO"), 0.35),
])
def test_campaign_reuses_both_statistics_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...], fraction: float,
) -> None:
    calls = []

    def calculate(model: OstErbModel, inputs: ErbModelInput) -> SimpleNamespace:
        assert inputs.config.assessment_mode is AssessmentMode.CUMULATIVE
        workers = model.refinement.workers if model.refinement else None
        calls.append((model.anomaly_samples, model.node_samples, workers))
        value = 99 if workers else 100
        products = [
            SimpleNamespace(
                kind=kind,
                spectrum=SimpleNamespace(
                    particle=particle, x=(1., 2.), y=(value, value),
                    transformation_chain=(SimpleNamespace(parameters={
                        "appendix_e_support": "covered" if fraction == 0 else "partial_contribution",
                    }),),
                    y_unit=SimpleNamespace(value=kind.value), integral_conserved=lambda: value,
                ),
            )
            for kind in (*check.KINDS, RadiationProductKind.MEAN_FLUX)
            for particle in (Particle.ELECTRON, Particle.PROTON)
        ]
        metadata: tuple[tuple[str, str], ...] = (
            ("solar_fraction_max", str(fraction)),
            ("proton_support_complete", "true"),
            ("proton_max_support_complete", "false"),
            ("electron_support_complete", "true"),
            ("electron_max_support_complete", "false" if workers else "true"),
            ("proton_max_unsupported_valid_samples", "2"),
        )
        if workers:
            metadata += (("adaptive_rounds", "[1,2]"),)
        return SimpleNamespace(products=products, method_metadata=metadata)

    monkeypatch.setattr(OstErbModel, "calculate", calculate)
    path = tmp_path / "report.json"
    args = ["--output", str(path), "--workers", "2"]
    if len(names) == 1:
        args += ["--orbit", names[0]]
    check.main(args)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == "radar.stage4.erb_sampling.v2"
    assert set(report["cases"]) == set(names)
    assert report["status"] == "INCOMPLETE" and not report["normative_export_allowed"]
    for case in report["cases"].values():
        assert len(case["runs"]) == 5
        assert case["runs"]["adaptive"]["metadata"]["adaptive_rounds"] == [1, 2]
        assert len(case["comparisons"]) == 5
        assert case["runs"]["48x36"]["metadata"]["proton_max_unsupported_valid_samples"] == "2"
        uniform_diff = case["comparisons"]["48x36_vs_384x288"]
        assert uniform_diff["proton maximum_flux"]["below_one_percent"] is True
        assert uniform_diff["proton mission_fluence"]["below_one_percent"] is (
            True if fraction == 0 else None
        )
        assert uniform_diff["electron maximum_flux"]["below_one_percent"] is True
        assert uniform_diff["electron mission_fluence"]["below_one_percent"] is True
        diffs = case["comparisons"]["adaptive_vs_384x288"]
        assert len(diffs) == 4 and all(s["integral_percent"] == 1 for s in diffs.values())
        assert diffs["proton maximum_flux"]["below_one_percent"] is False
        assert diffs["electron maximum_flux"]["below_one_percent"] is None
        assert diffs["electron mission_fluence"]["below_one_percent"] is (
            False if fraction == 0 else None
        )
    with pytest.raises(SystemExit):
        check.main(args)
    uniform = [(a, n, None) for a, n in check.GRIDS]
    assert calls == [*uniform, (48, 36, 2)] * len(names)


def test_time_campaign_recalculates_midpoints_without_releasing_partial_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from radar.erb import ErbFieldLineSample

    def trace(samples, coefficients):
        return (ErbFieldLineSample(1.3, 1.56, 1.56, 1.0, True),) * len(samples)

    monkeypatch.setattr("radar.erb.model.ost_l_shell_b_over_b0_for_orbit", trace)
    path = tmp_path / "time.json"
    args = ["--output", str(path), "--orbit", "LEO", "--track-longitude-deg"]
    with pytest.raises(SystemExit):
        check.main([*args, "inf"])
    check.main([*args, "-45"])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == "radar.stage4.erb_time_track.v1"
    assert report["status"] == "INCOMPLETE" and not report["normative_export_allowed"]
    assert report["policy"]["initial_node_longitude_deg"] == 315
    case = report["cases"]["LEO"]
    assert set(case["comparisons"]) == {"92_vs_184", "184_vs_368"}
    for steps in (92, 184, 368):
        run = case["runs"][str(steps)]
        assert run["grid"] == [10, steps]
        assert run["metadata"]["track_initial_node_longitude_deg"] == "315.0"
        assert run["spectra"]["proton mission_fluence"]["intervals"] == {
            "full": 0, "partial": 10 * steps, "missing": 0,
        }
    for pair in case["comparisons"].values():
        assert pair["proton mission_fluence"]["below_one_percent"] is None
        assert pair["proton maximum_flux"]["below_one_percent"] is True
        assert pair["proton maximum_flux"]["finite_power_band_percent"] == 0
    with pytest.raises(SystemExit):
        check.main([*args, "0"])
