"""Portable orchestration tests; physical quadrature is tested independently."""
from __future__ import annotations

from dataclasses import asdict, replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from radar.core.spectra import ShieldingDescriptor, TransformationStep
from radar.core.spectrum_ops import derive_spectrum
from radar.core.types import AssessmentMode, SpectrumLocation, SpectrumOrdinateBasis
from radar.shielding.proton_al import log_bin_edges_from_centers
from test_proton_output_grid_primary import _source


@pytest.fixture
def runner() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/validate_proton_incident_panels.py"
    spec = spec_from_file_location("incident_panel_runner_test", path)
    assert spec is not None and spec.loader is not None
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def _setup(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> tuple[Path, list[dict[str, Any]]]:
    sources = {(n, mode): replace(_source(mode), transformation_chain=(TransformationStep(
        "synthetic_source", "1", (("level", str(n)), ("mode", mode.value)),
    ),)) for n in (1, 2, 4) for mode in AssessmentMode}
    centers = (1.5, 3., 6.)
    edges = log_bin_edges_from_centers(centers)
    refs = {mode: {"grids": {"output_centers_mev": {"81": centers},
                             "comparison_window_mev": (edges[0], edges[-1])},
        "source_records": {str(n): json.loads(json.dumps(asdict(sources[n, mode]))) for n in (2, 4)},
        "cases": [{"source_level": n, "output_bins": 81, "input_piecewise_linear_integral": 43.,
                   "components": {"secondary": {"measures": {"covered_window_integral": 1.}}}}
                  for n in (2, 4)]} for mode in AssessmentMode}
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["runner", "--source-report", "not_read.gz",
        "--source-sha256", "0" * 64, "--subdivisions", "2", "--output", str(output)])
    monkeypatch.setattr(runner, "_pins", lambda _: {"fixture": "constant"})
    monkeypatch.setattr(runner, "_references", lambda: refs)
    monkeypatch.setattr(runner, "load_proton_grid_sources",
                        lambda *args: SimpleNamespace(sources=sources, metadata={"test_only": True}))
    monkeypatch.setattr(runner, "load_normative_shielding_tables", lambda **kwargs:
                        SimpleNamespace(proton_al_range="range", secondary_proton_kernel="kernel"))
    calls: list[dict[str, Any]] = []

    def calculate(**kwargs: Any) -> Any:
        calls.append(kwargs)
        outputs = tuple(derive_spectrum(s, x=centers, y=(1., 2., 3.),
            ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE, bin_edges=edges,
            location=SpectrumLocation.BEHIND_SHIELD,
            shielding=ShieldingDescriptor("aluminium", .1), model="synthetic_batch_stub",
            transformation=TransformationStep("synthetic_batch_stub", "1", ()))
            for s in kwargs["sources"])
        return SimpleNamespace(spectra=outputs, diagnostics={"test_only": True})

    monkeypatch.setattr(runner, "calculate_secondary_panel_spectra", calculate)
    return output, calls


def test_batch_order_geometry_mode_and_false_qualification_flags(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    output, calls = _setup(runner, monkeypatch, tmp_path)
    runner.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(calls) == 1 and len(calls[0]["sources"]) == 6
    assert calls[0]["options"].subdivisions == 2
    assert calls[0]["depth_steps"] == 24 and calls[0]["survival_integration_steps"] == 64
    assert report["depth_steps"] == 24 and report["survival_integration_steps"] == 64
    assert calls[0]["thickness_g_cm2"] == .1
    assert len(report["source_comparisons"]) == 4
    for row, (level, mode), source in zip(report["cases"], runner.ORDER, calls[0]["sources"], strict=True):
        assert row["source_level"] == level and row["mode"] == mode.value
        assert row["source"] == json.loads(json.dumps(asdict(source)))
        assert row["spectrum"]["mission_duration_s"] == source.mission_duration_s
        assert row["spectrum"]["transformation_chain"][:-1] == row["source"]["transformation_chain"]
        assert row["spectrum"]["bin_edges"] == list(log_bin_edges_from_centers(
            calls[0]["output_energy_centers_mev"],
        ))
        assert row["input_piecewise_linear_integral"] == pytest.approx(43.)
        assert row["metrics"]["fully_covered"]
    for key in ("source_grids_remapped", "implicit_time_factor_applied", "physical_accuracy_verified",
                "depth_quadrature_convergence_verified", "normative_export_allowed",
                "stage4_complete", "production_defaults_changed"):
        assert report[key] is False
    assert report["hashes_unchanged"] and report["status"] == "INCOMPLETE"


def test_depth_48_reaches_operator_and_report_without_changing_other_inputs(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    output, calls = _setup(runner, monkeypatch, tmp_path)
    runner.main()
    default_report = json.loads(output.read_text(encoding="utf-8"))
    source_snapshots = tuple(asdict(s) for s in calls[0]["sources"])

    refined_output = tmp_path / "depth48.json"
    arguments = list(sys.argv)
    arguments[arguments.index("--output") + 1] = str(refined_output)
    monkeypatch.setattr(sys, "argv", [*arguments, "--depth-steps", "48"])
    runner.main()
    refined_report = json.loads(refined_output.read_text(encoding="utf-8"))

    assert len(calls) == 2
    assert calls[0]["depth_steps"] == default_report["depth_steps"] == 24
    assert calls[1]["depth_steps"] == refined_report["depth_steps"] == 48
    assert {k: v for k, v in calls[0].items() if k != "depth_steps"} == {
        k: v for k, v in calls[1].items() if k != "depth_steps"
    }
    assert tuple(asdict(s) for s in calls[0]["sources"]) == source_snapshots
    assert tuple(asdict(s) for s in calls[1]["sources"]) == source_snapshots
    assert {k: v for k, v in default_report.items() if k not in ("depth_steps", "elapsed_s")} == {
        k: v for k, v in refined_report.items() if k not in ("depth_steps", "elapsed_s")
    }


@pytest.mark.parametrize("value", ("48.0", "0", "-1", "192"))
def test_invalid_depth_is_rejected_before_calculation(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str,
) -> None:
    output, calls = _setup(runner, monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--depth-steps", value])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert not calls and not output.exists()


def test_bin_depth_options_and_independent_budgets_reach_operator(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    output, calls = _setup(runner, monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", [*sys.argv,
        "--depth-partition-strategy", "per_output_bin_active_cells", "--depth-steps", "96",
        "--max-bin-responses", "12345", "--max-depth-samples", "234567", "--max-depth-knots", "8192",
    ])
    runner.main()
    options = calls[0]["options"]
    assert options.depth_partition_strategy == "per_output_bin_active_cells"
    assert options.max_bin_response_evaluations == 12345
    assert options.max_depth_samples == 234567
    assert calls[0]["depth_steps"] == 96
    assert calls[0]["depth_quadrature"].max_depth_knots == 8192
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["depth_options"]["max_depth_knots"] == 8192
    assert report["options"]["depth_partition_strategy"] == "per_output_bin_active_cells"
    assert report["normative_export_allowed"] is False


@pytest.mark.parametrize("kind", ("bin_edges", "paired_chain"))
def test_geometry_and_paired_source_trace_corruption_never_publish(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str,
) -> None:
    output, calls = _setup(runner, monkeypatch, tmp_path)
    original = runner.calculate_secondary_panel_spectra

    def corrupted(**kwargs: Any) -> Any:
        batch = original(**kwargs)
        spectra = list(batch.spectra)
        if kind == "bin_edges":
            edges = spectra[0].bin_edges
            assert edges is not None
            # Keep endpoint coverage and every centre inside its bin. Only
            # the exact requested logarithmic interior boundary is violated.
            spectra[0] = replace(spectra[0], bin_edges=(edges[0], edges[1] + .01, *edges[2:]))
        else:
            # Same temporal mode, another source level: mode/unit checks
            # alone cannot discover this provenance substitution.
            assert spectra[0].assessment_mode is spectra[2].assessment_mode
            assert spectra[0].transformation_chain != spectra[2].transformation_chain
            spectra[0] = replace(spectra[0], transformation_chain=spectra[2].transformation_chain)
        assert spectra[0].production_contract_violations() == (
            "incomplete spectra cannot be released as production results",
        )
        return SimpleNamespace(spectra=tuple(spectra), diagnostics=batch.diagnostics)

    monkeypatch.setattr(runner, "calculate_secondary_panel_spectra", corrupted)
    with pytest.raises(ValueError):
        runner.main()
    assert len(calls) == 1 and not output.exists()


@pytest.mark.parametrize("kind", ("pins", "mode", "cardinality", "budget"))
def test_bad_result_or_changed_inputs_never_publish(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str,
) -> None:
    output, calls = _setup(runner, monkeypatch, tmp_path)
    if kind == "pins":
        values = iter(({"pin": "before"}, {"pin": "after"}))
        monkeypatch.setattr(runner, "_pins", lambda _: next(values))
    elif kind == "budget":
        times = iter((0., 601.))
        monkeypatch.setattr(runner, "perf_counter", lambda: next(times))
    else:
        original = runner.calculate_secondary_panel_spectra

        def corrupted(**kwargs: Any) -> Any:
            result = original(**kwargs)
            spectra = result.spectra[:-1] if kind == "cardinality" else tuple(reversed(result.spectra))
            return SimpleNamespace(spectra=spectra, diagnostics={})

        monkeypatch.setattr(runner, "calculate_secondary_panel_spectra", corrupted)
    with pytest.raises((ValueError, RuntimeError, TimeoutError)):
        runner.main()
    assert len(calls) == 1 and not output.exists()


def test_existing_report_is_not_replaced(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    output, calls = _setup(runner, monkeypatch, tmp_path)
    output.write_text("retained", encoding="utf-8")
    with pytest.raises(SystemExit):
        runner.main()
    assert not calls and output.read_text(encoding="utf-8") == "retained"
