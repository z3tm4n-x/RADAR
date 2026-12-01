"""Independent output bins preserve the full guarded proton point source."""
from __future__ import annotations

from dataclasses import asdict, replace
from math import exp, inf, isfinite, nextafter
from typing import cast

import pytest

from radar.core.spectra import ModelReference, ParticleSpecies, Spectrum1D
from radar.core.types import (
    AngularBasis, AssessmentMode, Particle, RadiationSource, SpectrumAxisKind,
    SpectrumCompleteness, SpectrumLocation, SpectrumOrdinateBasis, SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit
from radar.shielding.proton_al import (
    PROTON_AL_PRIMARY_CSDA_MODEL, ProtonAlRangeEnergyTable,
    log_bin_edges_from_centers, shield_proton_spectrum_primary_through_al,
    validate_proton_output_energy_centers,
)
from radar.shielding.proton_al_survival import (
    AL27_MOLAR_MASS_G_MOL, AVOGADRO_CONSTANT_MOL_INV, BARN_CM2,
    Al27NonelasticCrossSectionTable, apply_proton_nonelastic_survival_to_primary_spectrum,
)

_JUMP_LEFT = 2.0
_JUMP_RIGHT = nextafter(_JUMP_LEFT, inf)
_OUTPUT_GRID = (1.5, 3.0, 6.0)
_LONG_OUTPUT_GRID = (1.25, 1.75, 2.5, 3.5, 5.0, 7.0)
_THICKNESS = .25


def _source(mode: AssessmentMode = AssessmentMode.PEAK) -> Spectrum1D:
    peak = mode is AssessmentMode.PEAK
    return Spectrum1D(
        x=(1.0, _JUMP_LEFT, _JUMP_RIGHT, 8.0), y=(1.0, 1.0, 7.0, 7.0),
        x_unit=Unit.MEV, y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        quantity=(SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if peak
                  else SpectrumQuantity.DIFFERENTIAL_FLUENCE),
        particle=Particle.PROTON, source=RadiationSource.GCR, model="analytic_test_source",
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY,
        angular_basis=AngularBasis.OMNIDIRECTIONAL_4PI,
        temporal_basis=TemporalBasis.SOURCE_MAXIMUM if peak else TemporalBasis.MISSION_TOTAL,
        location=SpectrumLocation.ON_ORBIT, species=ParticleSpecies("H", 1, 1),
        assessment_mode=mode, mission_duration_s=None if peak else 123456.0,
        model_reference=ModelReference("analytic_test_source", "1", ("test_only",), ("test_only",)),
        completeness=SpectrumCompleteness.INCOMPLETE, incomplete_reasons=("Analytic test fixture.",),
    )


def _table() -> ProtonAlRangeEnergyTable:
    # Exactly the linear R(E)=E model, hence E_in=E_out+thickness.
    return ProtonAlRangeEnergyTable((.125, 16.0), (.125, 16.0), (1.0, 1.0))


def _zero_xs(upper: float = 32.0) -> Al27NonelasticCrossSectionTable:
    return Al27NonelasticCrossSectionTable(3, (0.0, upper), (0.0, 0.0))


def _analytic_source_area(lower: float, upper: float) -> float:
    """Independent antiderivative: constants 1/7 and the one-ULP linear jump."""
    lower, upper = max(lower, 1.0), min(upper, 8.0)
    if lower >= upper:
        return 0.0
    area = max(0.0, min(upper, _JUMP_LEFT) - lower)
    a, b = max(lower, _JUMP_LEFT), min(upper, _JUMP_RIGHT)
    if a < b:
        area += b - a + 3.0 * (
            (b - _JUMP_LEFT)**2 - (a - _JUMP_LEFT)**2
        ) / (_JUMP_RIGHT - _JUMP_LEFT)
    area += 7.0 * max(0.0, upper - max(lower, _JUMP_RIGHT))
    return area


@pytest.mark.parametrize("mode", [AssessmentMode.PEAK, AssessmentMode.CUMULATIVE])
@pytest.mark.parametrize("output_grid", [_OUTPUT_GRID, _LONG_OUTPUT_GRID])
def test_primary_keeps_all_source_guards_and_matches_independent_mapped_integrals(
    mode: AssessmentMode, output_grid: tuple[float, ...],
) -> None:
    source = _source(mode)
    before = asdict(source)
    result = shield_proton_spectrum_primary_through_al(
        spectrum=source, table=_table(), thickness_g_cm2=_THICKNESS,
        output_energy_centers_mev=output_grid,
    )
    assert asdict(source) == before
    assert result.x == output_grid and len(result.x) != len(source.x)
    assert result.bin_edges == log_bin_edges_from_centers(output_grid)
    assert result.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
    assert result.bin_edges is not None
    for lower, upper, density in zip(result.bin_edges, result.bin_edges[1:], result.y):
        expected = _analytic_source_area(lower + _THICKNESS, upper + _THICKNESS)
        assert density * (upper-lower) == pytest.approx(expected, rel=2e-14, abs=1e-15)
    assert result.x_unit is source.x_unit and result.y_unit is source.y_unit
    assert result.assessment_mode is mode and result.temporal_basis is source.temporal_basis
    assert result.mission_duration_s == source.mission_duration_s
    assert result.completeness is SpectrumCompleteness.INCOMPLETE
    assert set(source.incomplete_reasons).issubset(result.incomplete_reasons)
    assert result.production_contract_violations() == (
        "incomplete spectra cannot be released as production results",
    )
    parameters = dict(next(step for step in result.transformation_chain
                           if step.name == PROTON_AL_PRIMARY_CSDA_MODEL).parameters)
    assert parameters["output_grid_policy"] == "explicit_centers_full_source_unchanged"
    assert parameters["input_source_node_count"] == "4"
    assert parameters["output_node_count"] == str(len(output_grid))
    assert parameters["source_grid_remapped"] == "false"
    assert parameters["geometry"] == "centered_spherical_shell"
    # Removing a guard would replace the step by a long ramp: it is NOT what
    # the explicit output grid does. This independent control must differ.
    coarsened = replace(source, x=(1.0, 2.0, 8.0), y=(1.0, 1.0, 7.0))
    wrong = shield_proton_spectrum_primary_through_al(
        spectrum=coarsened, table=_table(), thickness_g_cm2=_THICKNESS,
        output_energy_centers_mev=output_grid,
    )
    assert max(abs(a/b-1.0) for a, b in zip(wrong.y, result.y)) > .1


def test_guard_grid_is_not_silently_modified_when_no_output_grid_is_requested() -> None:
    with pytest.raises(ValueError, match="center.*inside|bin_edges.*increasing"):
        shield_proton_spectrum_primary_through_al(
            spectrum=_source(), table=_table(), thickness_g_cm2=_THICKNESS,
        )


@pytest.mark.parametrize("output_grid", [_OUTPUT_GRID, _LONG_OUTPUT_GRID])
def test_zero_mt3_preserves_primary_on_the_different_output_grid(
    output_grid: tuple[float, ...],
) -> None:
    source = _source()
    primary = shield_proton_spectrum_primary_through_al(
        spectrum=source, table=_table(), thickness_g_cm2=_THICKNESS,
        output_energy_centers_mev=output_grid,
    )
    survived = apply_proton_nonelastic_survival_to_primary_spectrum(
        spectrum=source, stopping_table=_table(), cross_section_table=_zero_xs(),
        thickness_g_cm2=_THICKNESS, output_energy_centers_mev=output_grid,
    )
    assert survived.x == primary.x == output_grid
    assert survived.y == primary.y and survived.bin_edges == primary.bin_edges
    assert all(isfinite(value) for value in survived.y)
    assert set(primary.incomplete_reasons).issubset(survived.incomplete_reasons)


def test_nonzero_survival_uses_the_selected_output_centres_for_its_paths() -> None:
    # sigma(E)=100*E barns and stopping=1 give an independent exact integral:
    # int_E^(E+d) sigma(E') dE' = 100*d*(E+d/2).
    source = _source()
    primary = shield_proton_spectrum_primary_through_al(
        spectrum=source, table=_table(), thickness_g_cm2=_THICKNESS,
        output_energy_centers_mev=_OUTPUT_GRID,
    )
    survived = apply_proton_nonelastic_survival_to_primary_spectrum(
        spectrum=source, stopping_table=_table(),
        cross_section_table=Al27NonelasticCrossSectionTable(3, (0.0, 32.0), (0.0, 3200.0)),
        thickness_g_cm2=_THICKNESS, output_energy_centers_mev=_OUTPUT_GRID,
        integration_steps=4,
    )
    coefficient = AVOGADRO_CONSTANT_MOL_INV / AL27_MOLAR_MASS_G_MOL * BARN_CM2
    expected = tuple(value * exp(-coefficient * 100.0 * _THICKNESS * (energy+_THICKNESS/2))
                     for energy, value in zip(_OUTPUT_GRID, primary.y))
    assert survived.y == pytest.approx(expected, rel=3e-14, abs=0.0)
    assert all(0.0 < result < value for result, value in zip(survived.y, primary.y))


def test_survival_coverage_keeps_source_edges_even_when_output_grid_is_smaller() -> None:
    # Every explicit output bin edge and point is below 12 MeV; the positive
    # ORIGINAL last source cell extends to 16 MeV and must still block release.
    assert log_bin_edges_from_centers(_OUTPUT_GRID)[-1] < 12.0
    result = apply_proton_nonelastic_survival_to_primary_spectrum(
        spectrum=_source(), stopping_table=_table(), cross_section_table=_zero_xs(12.0),
        thickness_g_cm2=_THICKNESS, output_energy_centers_mev=_OUTPUT_GRID,
    )
    assert result.completeness is SpectrumCompleteness.INCOMPLETE
    assert any("TENDL incident-energy support [0, 12] MeV" in reason
               for reason in result.incomplete_reasons)


@pytest.mark.parametrize("bin_average", [False, True])
def test_valid_explicit_output_grid_does_not_change_any_zero_shield_output_metadata(
    bin_average: bool,
) -> None:
    source = _source()
    if bin_average:
        source = replace(source, x=(1.5, 3.0, 6.0), y=(1.0, 2.0, 3.0),
                         ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
                         bin_edges=(1.0, 2.0, 4.0, 8.0))
    default_primary = shield_proton_spectrum_primary_through_al(
        spectrum=source, table=_table(), thickness_g_cm2=0.0,
    )
    explicit_primary = shield_proton_spectrum_primary_through_al(
        spectrum=source, table=_table(), thickness_g_cm2=0.0,
        output_energy_centers_mev=(1.0, 10.0, 100.0),
    )
    assert asdict(default_primary) == asdict(explicit_primary)
    assert explicit_primary.x == source.x and explicit_primary.y == source.y
    assert explicit_primary.ordinate_basis is source.ordinate_basis
    assert explicit_primary.bin_edges == source.bin_edges
    default_survival = apply_proton_nonelastic_survival_to_primary_spectrum(
        spectrum=source, stopping_table=_table(), cross_section_table=_zero_xs(),
        thickness_g_cm2=0.0,
    )
    explicit_survival = apply_proton_nonelastic_survival_to_primary_spectrum(
        spectrum=source, stopping_table=_table(), cross_section_table=_zero_xs(),
        thickness_g_cm2=0.0, output_energy_centers_mev=(1.0, 10.0, 100.0),
    )
    assert asdict(default_survival) == asdict(explicit_survival)


@pytest.mark.parametrize("invalid", [
    [], [1.0, 2.0], (), (1.0,), (True, 2.0), (1.0, False),
    ("1", 2.0), (1+0j, 2.0), (1.0, float("nan")), (1.0, inf),
    (-1.0, 1.0), (0.0, 1.0), (2.0, 1.0), (1.0, 1.0),
    (_JUMP_LEFT, _JUMP_RIGHT), (1e-300, 1e300),
    pytest.param((1.0, 10**400), id="integer_overflow"),
])
def test_invalid_explicit_grid_is_rejected_by_helper_and_both_zero_operators(
    invalid: object,
) -> None:
    grid = cast("tuple[float, ...]", invalid)
    with pytest.raises(ValueError, match="Explicit proton output"):
        validate_proton_output_energy_centers(grid)
    # Validation must happen even before an otherwise trivial zero branch.
    with pytest.raises(ValueError, match="Explicit proton output"):
        shield_proton_spectrum_primary_through_al(
            spectrum=_source(), table=_table(), thickness_g_cm2=0.0,
            output_energy_centers_mev=grid,
        )
    with pytest.raises(ValueError, match="Explicit proton output"):
        apply_proton_nonelastic_survival_to_primary_spectrum(
            spectrum=_source(), stopping_table=_table(), cross_section_table=_zero_xs(),
            thickness_g_cm2=0.0, output_energy_centers_mev=grid,
        )


def test_validator_accepts_none_and_immutable_real_positive_output_centres() -> None:
    validate_proton_output_energy_centers(None)
    validate_proton_output_energy_centers((1, 2, 4))
    validate_proton_output_energy_centers(_OUTPUT_GRID)


def test_explicit_output_grid_does_not_enable_unsupported_bin_average_source_transport() -> None:
    source = replace(_source(), x=(1.5, 3.0, 6.0), y=(1.0, 2.0, 3.0),
                     ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
                     bin_edges=(1.0, 2.0, 4.0, 8.0))
    with pytest.raises(ValueError, match="requires point-sample source"):
        shield_proton_spectrum_primary_through_al(
            spectrum=source, table=_table(), thickness_g_cm2=_THICKNESS,
            output_energy_centers_mev=(1.0, 2.0, 4.0),
        )
