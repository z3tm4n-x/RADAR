"""Portable orchestration tests; physical quadrature is tested independently."""
from __future__ import annotations

from dataclasses import asdict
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
    sources = {(n, mode): _source(mode) for n in (1, 2, 4) for mode in AssessmentMode}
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
    assert calls[0]["thickness_g_cm2"] == .1
    assert len(report["source_comparisons"]) == 4
    for row, (level, mode), source in zip(report["cases"], runner.ORDER, calls[0]["sources"], strict=True):
        assert row["source_level"] == level and row["mode"] == mode.value
        assert row["source"] == json.loads(json.dumps(asdict(source)))
        assert row["spectrum"]["mission_duration_s"] == source.mission_duration_s
        assert row["input_piecewise_linear_integral"] == pytest.approx(43.)
        assert row["metrics"]["fully_covered"]
    for key in ("source_grids_remapped", "implicit_time_factor_applied", "physical_accuracy_verified",
                "depth_quadrature_convergence_verified", "normative_export_allowed",
                "stage4_complete", "production_defaults_changed"):
        assert report[key] is False
    assert report["hashes_unchanged"] and report["status"] == "INCOMPLETE"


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
