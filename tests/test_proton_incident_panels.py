"""Independent analytic checks of bounded vector incident-energy panels."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from math import fsum, inf, nextafter
from typing import Any, Callable

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode, Particle, RadiationProductKind, SpectrumOrdinateBasis
from radar.core.units import Unit
from radar.shielding import proton_incident_panels as panels
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, log_bin_edges_from_centers
from radar.shielding.proton_al_secondary import (
    PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON,
    PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON,
    PROTON_AL_SECONDARY_DEPTH_CROSSING_QUADRATURE_REASON,
    PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
    PROTON_AL_SECONDARY_PARTITION_BUDGET_REASON,
    PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
    PROTON_AL_SECONDARY_SUPPORT_OPERATOR,
    Al27CrossSectionTable,
    DepthCrossingQuadrature,
    SecondaryProtonKernel,
    SecondaryProtonProductDistribution,
    _SingleIncidentResponse,
    calculate_secondary_proton_spectrum_through_al,
)
from radar.shielding.proton_al_survival import (
    AL27_MOLAR_MASS_G_MOL,
    AVOGADRO_CONSTANT_MOL_INV,
    BARN_CM2,
    Al27NonelasticCrossSectionTable,
)
from test_gcr_pipeline import _typed_mode_gcr_spectrum


OUTPUT = (2.0, 8.0, 32.0)  # Derived bins [1,4], [4,16], [16,64] MeV.
PHYSICAL_BLOCKERS = {
    PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
    PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON,
    PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
    PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON,
}


def _stopping() -> ProtonAlRangeEnergyTable:
    # Independent, exactly consistent linear R(E)=E and S=1 synthetic pair.
    return ProtonAlRangeEnergyTable((0.1, 1000.0), (0.1, 1000.0), (1.0, 1.0))


def _kernel() -> SecondaryProtonKernel:
    # Reactions are tabulated only through 200; zero MT3 covers the entire range.
    return SecondaryProtonKernel(
        products=(SecondaryProtonProductDistribution(
            mt=5, product_index=0, incident_energy_mev=(0.1, 200.0),
            yield_value=(1.0, 1.0), emitted_energy_mev_by_incident=((10.0, 20.0),) * 2,
            pdf_per_mev_by_incident=((0.1, 0.0),) * 2,
        ),),
        cross_sections_by_mt={5: Al27CrossSectionTable(
            mt=5, energy_mev=(0.1, 200.0), sigma_barn=(2.0, 2.0),
        )},
        nonelastic_cross_section=Al27NonelasticCrossSectionTable(
            mt=3, energy_mev=(0.1, 1000.0), sigma_barn=(0.0, 0.0),
        ),
    )


def _source(
    x: tuple[float, ...], y: tuple[float, ...] | None = None, *,
    mode: AssessmentMode = AssessmentMode.PEAK,
) -> Spectrum1D:
    kind = (RadiationProductKind.MAXIMUM_FLUX if mode is AssessmentMode.PEAK
            else RadiationProductKind.MISSION_FLUENCE)
    return replace(
        _typed_mode_gcr_spectrum(kind=kind, incomplete=True),
        x=x, y=y if y is not None else (1.0,) * len(x),
    )


def _counts(spectrum: Spectrum1D) -> float:
    edges = spectrum.bin_edges
    assert edges is not None
    return fsum(y * (hi - lo) for y, lo, hi in zip(spectrum.y, edges, edges[1:]))


def _run(sources: tuple[Spectrum1D, ...], **kwargs: Any) -> panels.SecondaryPanelResult:
    arguments: dict[str, Any] = {
        "sources": sources, "stopping_table": _stopping(), "kernel": _kernel(),
        "thickness_g_cm2": 1.0, "output_energy_centers_mev": OUTPUT, "depth_steps": 1,
    }
    arguments.update(kwargs)
    return panels.calculate_secondary_panel_spectra(**arguments)


def _install_response(
    monkeypatch: pytest.MonkeyPatch, value: Callable[[float], float],
) -> list[float]:
    """One count in the first exit bin; no transport-model assumption is tested."""
    energies: list[float] = []

    def response(**kwargs: Any) -> _SingleIncidentResponse:
        energy = float(kwargs["entrance_energy_mev"])
        energies.append(energy)
        centers = kwargs["output_centers_mev"]
        return _SingleIncidentResponse(
            counts=(value(energy), *((0.0,) * (len(centers) - 1))),
            reaction_energies=(energy, energy), attenuation_energies=(energy, energy),
            stopped_below_range_support=False, range_domain_mappings=0,
            production_samples=1, attenuation_missing=False,
        )

    monkeypatch.setattr(panels, "_single_incident_secondary_response", response)
    return energies


@pytest.mark.parametrize("subdivisions", (1, 2, 4))
@pytest.mark.parametrize("bounds,area", (
    ((199.0, 202.0), 1.5),  # l(E0)=1, then 201-E0, then zero.
    ((200.25, 200.75), 0.25),  # ALL entrance energies exceed 200, but reactions occur deeper.
))
def test_actual_kernel_matches_independent_200mev_support_triangle(
    subdivisions: int, bounds: tuple[float, float], area: float,
) -> None:
    result = _run((_source(bounds),), options=panels.IncidentPanelQuadrature(subdivisions=subdivisions))
    # Complete emitted PDF remains inside the output domain at every depth.
    coefficient = AVOGADRO_CONSTANT_MOL_INV / AL27_MOLAR_MASS_G_MOL * 2.0 * BARN_CM2
    assert _counts(result.spectra[0]) == pytest.approx(coefficient * area, rel=2e-10)
    assert _counts(result.spectra[0]) > 0.0
    assert PHYSICAL_BLOCKERS <= set(result.spectra[0].incomplete_reasons)
    assert any(PROTON_AL_SECONDARY_SUPPORT_OPERATOR in reason for reason in result.spectra[0].incomplete_reasons)


def test_point_source_integral_has_no_legacy_logarithmic_half_bin_tails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_response(monkeypatch, lambda energy: 1.0)
    source = _source((50.0, 100.0), (2.0, 2.0))
    result = _run((source,))
    expected = 2.0 * (100.0 - 50.0)
    assert _counts(result.spectra[0]) == pytest.approx(expected, rel=2e-14)
    legacy_edges = log_bin_edges_from_centers(source.x)
    legacy_mass = 2.0 * (legacy_edges[-1] - legacy_edges[0])
    assert abs(_counts(result.spectra[0]) - legacy_mass) > expected
    assert result.diagnostics["source_grid_remapped"] is False
    ledger = result.diagnostics["source_integrals_by_source"][0]
    assert ledger["total_point_source_integral"] == expected
    assert ledger["evaluated_point_source_integral"] == expected
    assert ledger["omitted_unknown_point_source_integral"] == 0.0


def test_linear_source_times_polynomial_response_matches_exact_integral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_response(monkeypatch, lambda energy: energy**2)
    # F(E)=2+3E; K(E)=E**2; a cubic is integrated exactly by GL4.
    source = _source((50.0, 100.0), (152.0, 302.0))
    expected = (2.0 / 3.0) * (100.0**3 - 50.0**3) + 0.75 * (100.0**4 - 50.0**4)
    assert _counts(_run((source,)).spectra[0]) == pytest.approx(expected, rel=3e-14)


def test_collinear_original_and_refined_sources_share_responses_without_changing_mass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_response(monkeypatch, lambda energy: 1.0)
    coarse = _source((50.0, 100.0), (2.0, 5.0))
    refined = _source((50.0, 60.0, 75.0, 100.0), (2.0, 2.6, 3.5, 5.0))
    result = _run((coarse, refined))
    assert tuple(_counts(s) for s in result.spectra) == pytest.approx((175.0, 175.0), rel=3e-14)
    assert len(calls) == len(set(calls))  # Batch cache is keyed by E, not by source index.
    assert result.diagnostics["response_evaluations"] == len(calls)
    assert coarse.x == (50.0, 100.0) and refined.x == (50.0, 60.0, 75.0, 100.0)


@pytest.mark.parametrize("subdivisions", (1, 2, 4))
def test_adjacent_float_source_mass_uses_normalized_coordinates(
    monkeypatch: pytest.MonkeyPatch, subdivisions: int,
) -> None:
    _install_response(monkeypatch, lambda energy: 1.0)
    left, right = 100.0, nextafter(100.0, inf)
    source = _source((left, right), (0.0, 1e16))
    result = _run((source,), options=panels.IncidentPanelQuadrature(subdivisions=subdivisions))
    exact_mass = 0.5 * (right - left) * 1e16
    assert exact_mass > 70.0
    assert _counts(result.spectra[0]) == pytest.approx(exact_mass, rel=3e-14)
    assert result.diagnostics["unresolved_response_resolution_panels"] > 0
    assert result.diagnostics["incident_quadrature_convergence_verified"] is False


def test_batched_fluence_and_peak_preserve_input_order_units_and_no_mission_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_response(monkeypatch, lambda energy: 1.0)
    cumulative = _source((50.0, 100.0), (3.0, 3.0), mode=AssessmentMode.CUMULATIVE)
    peak = _source((50.0, 100.0), (2.0, 2.0), mode=AssessmentMode.PEAK)
    result = _run((cumulative, peak))
    assert isinstance(result.spectra, tuple)
    assert [_counts(s) for s in result.spectra] == pytest.approx([150.0, 100.0], rel=2e-14)
    for source, output in zip((cumulative, peak), result.spectra, strict=True):
        assert output.assessment_mode is source.assessment_mode
        assert output.y_unit is source.y_unit and output.quantity is source.quantity
        assert output.mission_duration_s == source.mission_duration_s
        assert set(source.incomplete_reasons) <= set(output.incomplete_reasons)


def test_wholly_higher_unsupported_domain_is_unknown_not_a_physical_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_response(monkeypatch, lambda energy: pytest.fail("Proven outside response evaluated."))
    result = _run((_source((300.0, 350.0)),))
    assert calls == []
    assert all(value == 0.0 for value in result.spectra[0].y)
    assert any(PROTON_AL_SECONDARY_SUPPORT_OPERATOR in reason for reason in result.spectra[0].incomplete_reasons)
    assert result.diagnostics["omitted_unsupported_intervals"] > 0
    ledger = result.diagnostics["source_integrals_by_source"][0]
    assert ledger["total_point_source_integral"] == 50.0
    assert ledger["evaluated_point_source_integral"] == 0.0
    assert ledger["omitted_unknown_point_source_integral"] == 50.0
    assert result.diagnostics["physical_accuracy_verified"] is False
    assert result.diagnostics["normative_export_allowed"] is False


def test_ambiguous_float_just_above_inverse_cap_is_not_pruned_as_proven_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stress the screening proof, not a physical positive beyond support."""
    calls = _install_response(monkeypatch, lambda energy: 1.0)
    table = _stopping()
    inverse_cap = table.energy_at_range(table.range_at_energy(200.0) + 1.0)
    left = nextafter(inverse_cap, inf)
    right = nextafter(left, inf)
    # The conservative outward-rounded range predicate still touches the
    # supported domain, so inverse_cap alone cannot prove this interval zero.
    expanded_lower_range = nextafter(
        nextafter(table.range_at_energy(left), -inf) - nextafter(1.0, inf), -inf,
    )
    assert table.energy_at_range(expanded_lower_range) <= nextafter(200.0, inf)
    result = _run((_source((left, right), (1e16, 1e16)),))
    assert calls
    assert _counts(result.spectra[0]) == pytest.approx((right - left) * 1e16, rel=3e-14)


def test_response_budget_fails_preflight_before_any_kernel_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_response(monkeypatch, lambda energy: pytest.fail("Budget failed after response work."))
    source = _source(tuple(float(x) for x in range(50, 101)))
    with pytest.raises(ValueError, match="budget|evaluations|response"):
        _run((source,), options=panels.IncidentPanelQuadrature(max_response_evaluations=4))
    assert calls == []


def test_output_grid_sources_and_options_remain_immutable(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_response(monkeypatch, lambda energy: 1.0)
    source = _source((50.0, 100.0))
    before = deepcopy(source)
    options = panels.IncidentPanelQuadrature(subdivisions=2)
    result = _run((source,), options=options)
    assert source == before and OUTPUT == (2.0, 8.0, 32.0)
    assert result.spectra[0].x == OUTPUT
    assert result.spectra[0].bin_edges == log_bin_edges_from_centers(OUTPUT)
    with pytest.raises(FrozenInstanceError):
        options.subdivisions = 4  # type: ignore[misc]


def test_physical_blockers_and_old_depth_partition_fallback_are_retained() -> None:
    source = _source((50.0, 100.0))
    # Exit edge 9.5 crosses the PDF birth edge 10 at depth 0.5 for T=1.
    result = _run((source,), output_energy_centers_mev=(4.75, 19.0),
                  depth_quadrature=DepthCrossingQuadrature(max_depth_knots=0))
    reasons = set(result.spectra[0].incomplete_reasons)
    assert PHYSICAL_BLOCKERS <= reasons
    assert PROTON_AL_SECONDARY_DEPTH_CROSSING_QUADRATURE_REASON in reasons
    assert PROTON_AL_SECONDARY_PARTITION_BUDGET_REASON in reasons
    assert set(source.incomplete_reasons) <= reasons


def test_zero_shield_is_exact_legacy_zero_with_original_source_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_response(monkeypatch, lambda energy: pytest.fail("Zero shield invoked a response."))
    source = _source((100.0, nextafter(100.0, inf)), (2.0, 3.0))
    baseline = calculate_secondary_proton_spectrum_through_al(
        incident_spectrum=source, stopping_table=_stopping(), kernel=_kernel(),
        thickness_g_cm2=0.0, output_energy_centers_mev=OUTPUT,
    )
    result = _run((source,), thickness_g_cm2=0.0)
    assert result.spectra == (baseline,)
    assert result.spectra[0].x == source.x and result.spectra[0].bin_edges is None
    assert result.spectra[0].y == (0.0, 0.0) and calls == []


@pytest.mark.parametrize("kwargs", (
    {"subdivisions": 0}, {"subdivisions": 3}, {"subdivisions": True}, {"subdivisions": 1.0},
    {"max_response_evaluations": 0}, {"max_response_evaluations": -1},
    {"max_response_evaluations": True}, {"max_response_evaluations": 4.5},
))
def test_invalid_options_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        panels.IncidentPanelQuadrature(**kwargs)


@pytest.mark.parametrize("kwargs", (
    {"sources": ()}, {"sources": []}, {"thickness_g_cm2": -1.0},
    {"thickness_g_cm2": float("nan")}, {"thickness_g_cm2": True},
    {"depth_steps": 0}, {"depth_steps": True}, {"survival_integration_steps": 0},
    {"output_energy_centers_mev": (1.0, 1.0)}, {"output_energy_centers_mev": (1.0, inf)},
    {"output_energy_centers_mev": [2.0, 8.0, 32.0]}, {"options": None},
))
def test_invalid_inputs_fail_before_kernel_work(monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]) -> None:
    calls = _install_response(monkeypatch, lambda energy: pytest.fail("Invalid input reached response."))
    inputs = dict(kwargs)
    sources = inputs.pop("sources", (_source((50.0, 100.0)),))
    with pytest.raises(ValueError):
        _run(sources, **inputs)
    assert calls == []


@pytest.mark.parametrize("variant", ("bin_average", "electron", "wrong_units", "different_endpoints"))
def test_incompatible_source_contracts_are_rejected(monkeypatch: pytest.MonkeyPatch, variant: str) -> None:
    calls = _install_response(monkeypatch, lambda energy: pytest.fail("Invalid source reached response."))
    source = _source((50.0, 100.0))
    if variant == "bin_average":
        source = replace(source, ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
                         bin_edges=log_bin_edges_from_centers(source.x))
    elif variant == "electron":
        source = replace(source, particle=Particle.ELECTRON)
    elif variant == "wrong_units":
        source = replace(source, y_unit=Unit.DIFFERENTIAL_FLUENCE)
    sources: tuple[Spectrum1D, ...]
    if variant == "different_endpoints":
        sources = (source, _source((51.0, 100.0)))
    else:
        sources = (source,)
    with pytest.raises(ValueError):
        _run(sources)
    assert calls == []
