"""Exercise the reproducible ERB ladder without running the large numerical campaign."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from radar.core.types import AssessmentMode, Particle, RadiationProductKind
from radar.erb.model import ErbModelInput, OstErbModel
from scripts import check_erb_sampling as check


def test_peak_support_reports_partial_shell_even_just_outside_the_table():
    locations = [None] * 20
    locations[9] = [0., 0., 1.333038, 1.567019]
    locations[19] = [0., 0., 2.774643, 8.487669]
    proton, electron = check.peak_support(OstErbModel(), locations)
    assert proton["energy_mev"] == 300 and not proton["fully_supported"]
    assert proton["outside_shells"] == [{"l_shell": 1.3, "max_b_over_b0": 1.567}]
    assert electron["energy_mev"] == 6.5 and electron["fully_supported"]
    with pytest.raises(ValueError):
        check.peak_support(OstErbModel(), locations[:-1])


def test_compare_preserves_support_gaps_and_fails_exact_threshold() -> None:
    coarse = {"x": (1, 2, 3, 4), "y": (0, 0, 99, 2), "integral": 99}
    fine = {"x": (1, 2, 3, 4), "y": (0, 3, 100, 0), "integral": 100}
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
    zeros = {"x": (1, 2), "y": (0, 0), "integral": 0}
    empty = check.compare(zeros, zeros)
    assert empty["max_node_percent"] is empty["integral_percent"] is None
    assert not empty["below_one_percent"]
    lost = check.compare({"x": (1, 2), "y": (1, 0), "integral": 0.5}, zeros)
    assert lost["integral_zero_transition"] and lost["zero_transitions_mev"] == [1]
    assert lost["integral_percent"] is None and not lost["below_one_percent"]
    for bad in ({"x": (1, 2)}, {"y": (1,)}, {"unit": "other"}, {"integral": float("nan")}):
        with pytest.raises(ValueError):
            check.compare({**fine, **bad}, fine)


@pytest.mark.parametrize("names", [("HEO",), ("LEO", "GEO", "HEO")])
def test_campaign_reuses_both_statistics_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...],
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
                    y_unit=SimpleNamespace(value=kind.value), integral_conserved=lambda: value,
                ),
            )
            for kind in (*check.KINDS, RadiationProductKind.MEAN_FLUX)
            for particle in (Particle.ELECTRON, Particle.PROTON)
        ]
        metadata = (("adaptive_rounds", "[1,2]"),) if workers else ()
        return SimpleNamespace(products=products, method_metadata=metadata)

    monkeypatch.setattr(OstErbModel, "calculate", calculate)
    path = tmp_path / "report.json"
    args = ["--output", str(path), "--workers", "2"]
    if len(names) == 1:
        args += ["--orbit", names[0]]
    check.main(args)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert set(report["cases"]) == set(names)
    assert report["status"] == "INCOMPLETE" and not report["normative_export_allowed"]
    for case in report["cases"].values():
        assert len(case["runs"]) == 5
        assert case["runs"]["adaptive"]["metadata"]["adaptive_rounds"] == [1, 2]
        assert len(case["comparisons"]) == 5
        assert all(diff["below_one_percent"]
                   for diff in case["comparisons"]["48x36_vs_384x288"].values())
        diffs = case["comparisons"]["adaptive_vs_384x288"]
        assert len(diffs) == 4 and all(s["integral_percent"] == 1 for s in diffs.values())
    with pytest.raises(SystemExit):
        check.main(args)
    uniform = [(a, n, None) for a, n in check.GRIDS]
    assert calls == [*uniform, (48, 36, 2)] * len(names)
