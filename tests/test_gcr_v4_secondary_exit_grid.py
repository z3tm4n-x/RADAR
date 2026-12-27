"""Verify that the v4 exit-grid experiment changes bins, not incident physics."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
import json
from math import fsum, inf, nextafter
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as BASE
from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode, SpectrumAxisKind, SpectrumCompleteness, TemporalBasis
from radar.shielding.proton_al_secondary import _SingleIncidentResponse
from radar.shielding.proton_incident_panels import SecondaryPanelResult
from test_gcr_v4_proton_density import ARCHIVE_VERSION, archived_sources

LO, HI = BASE[12], BASE[19]  # incident gate ends on original source knots, inside supported panels
BOX_A, BOX_B = 3.75, 7.25  # exit band intentionally cuts bins; it does not touch the window ends
GL4_DIGEST = "e4ae6d4e92480bc95e22b1683447ef017c8e5241ba60ac0dc445138fba533cd7"


@pytest.fixture(scope="module")
def runner() -> Iterator[ModuleType]:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        module = import_module("check_gcr_v4_secondary_exit_grid")
        # Test the archived input against its actual producer, not today's model.
        # The source generator's own version guard and all original SHA pins stay intact.
        mp.setattr(module, "OST_GCR_SOURCE_VERSION", ARCHIVE_VERSION)
        yield module


@pytest.fixture(scope="module")
def source() -> Spectrum1D:
    return archived_sources(4)["LEO", AssessmentMode.CUMULATIVE]


def _supply(mp: pytest.MonkeyPatch, runner: ModuleType, s: Spectrum1D) -> None:
    def selected(level: int) -> dict[tuple[str, AssessmentMode], Spectrum1D]:
        assert level == 4  # never replace the 321-point fixed source with the old 161-point source
        return {("LEO", AssessmentMode.CUMULATIVE): s}

    mp.setattr(runner, "sources", selected)


def _forbidden(**_: Any) -> None:
    pytest.fail("A transport response was requested despite preflight or invalid input.")


@dataclass(frozen=True)
class Synthetic:
    report: dict[str, Any]
    raw: SecondaryPanelResult
    evaluated: set[float]


@pytest.fixture(scope="module")
def synthetic(runner: ModuleType, source: Spectrum1D) -> Synthetic:
    energies: set[float] = set()
    captured: list[SecondaryPanelResult] = []
    integrate = runner.panels.calculate_secondary_panel_spectra

    def capture(**kw: Any) -> SecondaryPanelResult:
        assert kw["sources"] == (source,) and kw["output_energy_centers_mev"] == source.x
        result: SecondaryPanelResult = integrate(**kw)
        captured.append(result)
        return result

    def known_response(
        *,
        entrance_energy_mev: float,
        output_edges_mev: tuple[float, ...],
        output_centers_mev: tuple[float, ...],
        thickness_g_cm2: float,
        depth_steps: int,
        survival_integration_steps: int,
        exit_depth_knots_g_cm2: tuple[float, ...],
        **_: Any,
    ) -> _SingleIncidentResponse:
        e = entrance_energy_mev
        assert e not in energies and output_centers_mev == source.x
        assert len(output_edges_mev) == 322
        assert (
            thickness_g_cm2,
            depth_steps,
            survival_integration_steps,
            exit_depth_knots_g_cm2,
        ) == (
            1.0,
            24,
            64,
            (),
        )
        energies.add(e)
        # K(E, E') = 1 + E × indicator_{E' in [BOX_A, BOX_B]} inside the gate,
        # elsewhere zero. Return *integrals per exit bin*, as the kernel requires.
        n = (
            tuple(
                (b - a) + e * max(0.0, min(b, BOX_B) - max(a, BOX_A))
                for a, b in zip(output_edges_mev, output_edges_mev[1:])
            )
            if LO < e < HI
            else (0.0,) * 321
        )
        return _SingleIncidentResponse(n, (e, e), (e, e), False, 0, 1, False)

    with pytest.MonkeyPatch.context() as mp:
        _supply(mp, runner, source)
        mp.setattr(runner.panels, "_single_incident_secondary_response", known_response)
        mp.setattr(runner.panels, "calculate_secondary_panel_spectra", capture)
        report = runner.run()
    (raw,) = captured  # No repeat of the 161-bin transport.
    return Synthetic(report=report, raw=raw, evaluated=energies)


def test_real_outer_integrator_matches_analytic_fluence_in_all_321_exit_bins(
    synthetic: Synthetic,
    source: Spectrum1D,
) -> None:
    report = synthetic.report
    assert len(synthetic.evaluated) == 1212
    assert (
        sha256(json.dumps(sorted(synthetic.evaluated), separators=(",", ":")).encode()).hexdigest()
        == GL4_DIGEST
    )
    x = source.x
    edges = report["output_edges_mev"]
    assert report["output_centers_mev"] == x and len(x) == 321
    assert edges[0] < x[0] < edges[1] < edges[-2] < x[-1] < edges[-1]
    i, j = x.index(LO), x.index(HI)
    segments = tuple(
        zip(x[i:j], x[i + 1 : j + 1], source.y[i:j], source.y[i + 1 : j + 1], strict=True)
    )
    # Independent antiderivatives of the piecewise-linear incident j(E) and E*j(E).
    area = fsum((b - a) * (u + v) / 2 for a, b, u, v in segments)
    moment = fsum((b - a) * ((2 * a + b) * u + (a + 2 * b) * v) / 6 for a, b, u, v in segments)
    assert area > 0 and moment > 0
    out = report["outputs"]["fine_321"]
    assert out["unit"] == "cm^-2 MeV^-1" and out["incomplete_reasons"]
    assert report["transport_evaluated"] and not report["normative_export_allowed"]
    for a, b, y, counted in zip(
        edges[:-1], edges[1:], out["ordinate_per_mev"], out["counts_cm_minus2"], strict=True
    ):
        spike = moment * max(0.0, min(b, BOX_B) - max(a, BOX_A))
        assert y == pytest.approx(area + spike / (b - a), rel=5e-14)
        clipped = min(x[-1], b) - max(x[0], a)
        assert counted == pytest.approx(area * clipped + spike, rel=5e-14)
    assert out["integral_cm_minus2"] == pytest.approx(
        area * (x[-1] - x[0]) + moment * (BOX_B - BOX_A), rel=5e-14
    )


def test_preflight_has_two_unequal_exit_layouts_and_no_simulated_response(
    runner: ModuleType,
    source: Spectrum1D,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _supply(monkeypatch, runner, source)
    monkeypatch.setattr(runner.panels, "calculate_secondary_panel_spectra", _forbidden)
    r = runner.run(preflight=True)
    assert r["transport_evaluated"] is False and "outputs" not in r and "diagnostics" not in r
    assert r["status"] == "INCOMPLETE" and r["physical_accuracy_verified"] is False
    a, b = (r["preflight_by_output"][str(n)] for n in (161, 321))
    assert a["gl4_energy_sha256"] == b["gl4_energy_sha256"] == GL4_DIGEST
    assert a["output_edges_sha256"] != b["output_edges_sha256"]
    for plan, size in ((a, 161), (b, 321)):
        assert (plan["output_bins"], plan["planned_vector_responses"]) == (size, 1212)
        assert plan["response_bin_evaluations"] == 1212 * size
        assert (
            plan["depth_partition_budget_exceeded"] is True
            and plan["depth_output_crossing_count"] == 0
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("angular_basis", None),
        ("mission_duration_s", 1.0),
        ("temporal_basis", TemporalBasis.SOURCE_MAXIMUM),
        ("assessment_mode", AssessmentMode.PEAK),
        ("axis_kind", SpectrumAxisKind.KINETIC_ENERGY_PER_NUCLEON),
    ],
)
def test_rejects_relabelled_source_even_with_original_xy(
    runner: ModuleType,
    source: Spectrum1D,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    _supply(monkeypatch, runner, replace(source, **{field: value}))
    monkeypatch.setattr(runner.panels, "calculate_secondary_panel_spectra", _forbidden)
    with pytest.raises(ValueError):
        runner.run()


def test_a_one_ulp_ordinate_change_is_not_the_pinned_source(
    runner: ModuleType,
    source: Spectrum1D,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = (source.y[0], nextafter(source.y[1], inf), *source.y[2:])
    _supply(monkeypatch, runner, replace(source, y=y))
    monkeypatch.setattr(runner.panels, "calculate_secondary_panel_spectra", _forbidden)
    with pytest.raises(ValueError):
        runner.run()


def test_rejects_an_older_model_reference_with_identical_numerical_source(
    runner: ModuleType,
    source: Spectrum1D,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert source.model_reference is not None
    old = replace(source.model_reference, version="unmatched_source_version")
    _supply(monkeypatch, runner, replace(source, model_reference=old))
    monkeypatch.setattr(runner.panels, "calculate_secondary_panel_spectra", _forbidden)
    with pytest.raises(ValueError):
        runner.run()


def test_count_alone_does_not_authenticate_gl4_energies(
    runner: ModuleType,
    source: Spectrum1D,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _supply(monkeypatch, runner, source)
    prepare = runner.panels._prepare_panels

    def changed(*args: Any, **kw: Any) -> tuple[tuple[Any, ...], int]:
        panels, limited = prepare(*args, **kw)
        i = next(i for i, p in enumerate(panels) if p.samples)
        (e, f, w), *rest = panels[i].samples
        substituted = replace(panels[i], samples=((nextafter(e, inf), f, w), *rest))
        return (*panels[:i], substituted, *panels[i + 1 :]), limited

    monkeypatch.setattr(runner.panels, "_prepare_panels", changed)
    monkeypatch.setattr(runner.panels, "calculate_secondary_panel_spectra", _forbidden)
    with pytest.raises(ValueError, match="GL4"):
        runner.run()


@pytest.mark.parametrize(
    ("key", "changed"),
    [
        ("planned_response_evaluations", 1211),
        ("response_evaluations", 1211),
        ("primitive_response_evaluations", 0),
        ("response_bin_evaluations", 1212 * 161),
        ("scalar_bin_response_evaluations", 1),
        ("common_source_node_count", 161),
        ("source_count", True),
        ("depth_partition_budget_exceeded", False),
        ("depth_output_crossing_count", 1),
        ("normative_export_allowed", True),
        ("implicit_time_factor_applied", True),
        ("physical_accuracy_verified", True),
        ("omitted_unsupported_intervals", 0),
    ],
)
def test_incomplete_or_different_transport_must_not_look_like_a_valid_witness(
    runner: ModuleType,
    synthetic: Synthetic,
    key: str,
    changed: object,
) -> None:
    with pytest.raises(ValueError):
        runner.validate_runtime({**synthetic.raw.diagnostics, key: changed})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("angular_basis", None),
        ("mission_duration_s", 1.0),
        ("completeness", SpectrumCompleteness.COMPLETE),
    ],
)
def test_relabelled_exit_result_is_not_accepted(
    runner: ModuleType,
    source: Spectrum1D,
    synthetic: Synthetic,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    _supply(monkeypatch, runner, source)
    (out,) = synthetic.raw.spectra
    bad = replace(synthetic.raw, spectra=(replace(out, **{field: value}),))
    monkeypatch.setattr(runner.panels, "calculate_secondary_panel_spectra", lambda **_: bad)
    with pytest.raises(ValueError):
        runner.run()
