"""Independent analytic witnesses for bounded CATIMA transport; no native binary."""
from __future__ import annotations

from dataclasses import replace
from math import exp, expm1, inf, log, nextafter
from typing import Any

import pytest

from radar.core.types import RadiationSource, SpectrumCompleteness, SpectrumOrdinateBasis
from radar.shielding.catima_hze import (
    CatimaIonStoppingTable, CatimaStoppingRow, _PathRange, transport_catima_primary,
)
from radar.shielding.primary_let import ElectronicLetProvenance, convert_primary_electronic_let
from hze_fixtures import _product

GRID = (.01, 1., 2., 3., 5., 10., 50000., 100000.)
PROVENANCE = ElectronicLetProvenance("catima_test", "catima_test", "Synthetic only", "Outside Si")


def rows(*, jump: bool = False) -> tuple[CatimaStoppingRow, ...]:
    result = []
    for material in (13, 14):
        for energy in GRID:
            electronic = 55.8 if material == 13 else 2000.
            radiative = (55.8 if material == 13 else 100000.) if jump and energy > 50000 else 0.
            result.append(CatimaStoppingRow(26, 55.8, material, energy, electronic, 0., radiative))
    return tuple(result)


def guard(*, jump: bool = False) -> CatimaStoppingRow:
    return CatimaStoppingRow(26, 55.8, 13, nextafter(50000., inf), 55.8, 0., 55.8 if jump else 0.)


def table(*, jump: bool = False) -> CatimaIonStoppingTable:
    return CatimaIonStoppingTable.from_rows(rows(jump=jump), right_limit_al=guard(jump=jump),
                                            dataset_ref="synthetic-catima-not-physical-evidence")


@pytest.mark.parametrize("power", [-2., -1., 0., 1., 1.+1e-9, 2., 3.5])
def test_analytic_range_and_inverse_match_independent_power_integral(power: float) -> None:
    nodes, mass = (1., 2., 8.), 4.
    values = tuple(e**power for e in nodes)
    path = _PathRange(nodes, values[:-1], values[1:], mass)
    for energy in (1., 1.25, 2., 3.4, 6.125, 8.):
        expected = mass*(log(energy) if power == 1 else expm1((1-power)*log(energy))/(1-power))
        assert path.at(energy) == pytest.approx(expected, rel=2e-14, abs=0.)
        assert path.invert(path.at(energy)) == pytest.approx(energy, rel=2e-14)


def test_slope_one_uses_exponential_inverse_not_linear_range_interpolation() -> None:
    path = _PathRange((1., 3., 10.), (1., 3.), (3., 10.), 4.)
    assert path.invert(path.at(3.)+1.) == pytest.approx(3.*exp(.25))


def test_one_sided_activation_does_not_create_epsilon_range_segment() -> None:
    model = table(jump=True)
    assert model.al_energy == GRID and len(model._al_path.ranges) == len(GRID)
    assert nextafter(50000., inf) not in model.al_energy
    at_boundary = 50000.-.01
    assert model.range_at_energy(50000.) == pytest.approx(at_boundary)
    assert model.range_at_energy(100000.) == pytest.approx(at_boundary+25000.)
    assert model.energy_at_range(at_boundary+1.) == pytest.approx(50002.)
    assert model._al_path.left[-1] == 111.6 and model._al_path.right[-1] == 111.6
    assert model._al_path.right[-2] == 55.8
    # Radiative Si stopping is never included in the electronic LET array.
    assert model.si_electronic_let == (2.,)*len(GRID)


def test_range_ignores_no_native_range_because_row_has_no_range_field() -> None:
    assert "range_g_cm2" not in CatimaStoppingRow.__dataclass_fields__
    model = table()
    assert model.mass_policy == "literal_source_A_numeric_transport_mass"
    assert not model.normative_export_allowed
    assert model.range_at_energy(.01) == 0.
    assert model.max_anchored_range_g_cm2 == pytest.approx(100000.-.01)


@pytest.mark.parametrize("peak", [False, True])
@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("shield", [0., .01, .1, 1., 3., 10.])
def test_all_reference_shields_preserve_units_counts_and_supported_measure(
    peak: bool, source: RadiationSource, shield: float,
) -> None:
    upstream = _product(source=source, peak=peak).spectrum
    result = transport_catima_primary(upstream, table(), shield, source_mass_parameter_u=55.8)
    assert result.ledger.source_integral == pytest.approx(140.)
    expected_low = max(0., 2*(shield+.01-10.))
    assert result.ledger.unresolved_low_residual_integral == pytest.approx(expected_low, abs=1e-10)
    assert result.ledger.supported_exit_integral == pytest.approx(140.-expected_low)
    assert result.ledger.represented_integral == pytest.approx(140.-expected_low)
    assert result.ledger.outside_al_domain_integral == 0
    assert abs(result.ledger.balance_residual) < 1e-10
    assert result.spectrum.y_unit is upstream.y_unit
    assert result.spectrum.quantity is upstream.quantity
    assert result.spectrum.assessment_mode is upstream.assessment_mode
    assert result.spectrum.mission_duration_s == upstream.mission_duration_s
    assert result.spectrum.angular_basis is upstream.angular_basis
    assert result.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
    assert not result.normative_export_allowed
    trace = dict(result.spectrum.transformation_chain[-1].parameters)
    assert trace["time_factor"] == trace["angular_factor"] == trace["density_factor"] == "none"
    assert trace["srim_splice"] == "none" and trace["native_range_used"] == "false"
    if shield == 0:
        assert result.spectrum.x is upstream.x and result.spectrum.y is upstream.y
        assert result.spectrum.ordinate_basis is upstream.ordinate_basis
    else:
        assert result.spectrum.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE


def test_outside_and_display_contributions_are_distinct_not_zero_filled() -> None:
    upstream = _product(x=(.005, 1., 100000., 100010.), y=(2.,)*4).spectrum
    result = transport_catima_primary(upstream, table(), 1., source_mass_parameter_u=55.8,
                                      output_edges=(2., 5., 9.))
    ledger = result.ledger
    assert ledger.source_integral == pytest.approx(200019.99)
    assert ledger.outside_al_domain_integral == pytest.approx(20.01)
    assert ledger.unresolved_low_residual_integral == pytest.approx(2.)
    assert ledger.represented_integral == pytest.approx(14.)
    assert ledger.below_output_window_integral == pytest.approx(3.98)
    assert ledger.above_output_window_integral > 0
    assert abs(ledger.balance_residual) < 1e-8
    assert not ledger.stopped_particle_classification_established


def test_zero_shield_identity_beyond_tables_and_missing_si_support() -> None:
    upstream = _product(x=(.005, 1., 100000., 100010.), y=(2.,)*4).spectrum
    result = transport_catima_primary(upstream, table(), 0., source_mass_parameter_u=55.8)
    assert result.spectrum.x is upstream.x and result.spectrum.y is upstream.y
    assert result.ledger.outside_al_domain_integral == 0
    let = convert_primary_electronic_let(result, let_edges=(0., 1., 2., 3.), provenance=PROVENANCE)
    assert let.ledger.outside_si_domain_integral == pytest.approx(20.01)
    assert let.ledger.mapped_integral == pytest.approx(199999.98)


def test_all_below_anchor_is_unresolved_not_proven_stopped() -> None:
    result = transport_catima_primary(_product().spectrum, table(), 100000., source_mass_parameter_u=55.8)
    assert result.exit_support is None and all(value == 0 for value in result.spectrum.y)
    assert result.ledger.unresolved_low_residual_integral == 140.
    assert result.ledger.supported_exit_integral == 0
    assert not result.ledger.stopped_particle_classification_established


def test_upper_incident_particles_can_exit_below_arbitrary_old_srim_boundary() -> None:
    upstream = _product(x=(5001., 5005., 5010.), y=(2.,)*3).spectrum
    result = transport_catima_primary(upstream, table(), 3., source_mass_parameter_u=55.8)
    assert result.exit_support == pytest.approx((4998., 5007.))
    assert result.integral_on_exit(0., 5000.) == pytest.approx(4.)
    assert result.ledger.represented_integral == pytest.approx(18.)


def test_exact_electronic_let_integral_across_three_branches() -> None:
    native = tuple(replace(row, stopping_electronic_mev_cm2_g=(1000. if row.energy_mev_per_nucleon in (1., 3.) else 3000.))
                   if row.material_z == 14 else row for row in rows())
    model = CatimaIonStoppingTable.from_rows(native, right_limit_al=guard(), dataset_ref="synthetic")
    upstream = _product(x=(1., 2., 5.), y=(1.,)*3).spectrum
    transport = transport_catima_primary(upstream, model, 0., source_mass_parameter_u=55.8)
    let = convert_primary_electronic_let(transport, let_edges=(0., 1., 2., 3., 4.), provenance=PROVENANCE)
    assert let.spectrum.y == pytest.approx((0., 2., 2., 0.))
    assert let.ledger.mapped_integral == pytest.approx(4.)
    assert let.ledger.balance_residual == pytest.approx(0., abs=1e-14)


@pytest.mark.parametrize("shield", [.01, .1, 1., 3., 10.])
@pytest.mark.parametrize("binned", [False, True])
def test_whole_cells_match_direct_preimages_even_with_cropped_display(
    shield: float, binned: bool,
) -> None:
    # Increasing, decreasing, flat and split Si segments, plus partial support.
    stops = dict(zip(GRID, (500., 1500., 2000., 4000., 1000., 1000., 5000., 1000.), strict=True))
    native = tuple(replace(row, stopping_electronic_mev_cm2_g=stops[row.energy_mev_per_nucleon])
                   if row.material_z == 14 else row for row in rows())
    model = CatimaIonStoppingTable.from_rows(native, right_limit_al=guard(), dataset_ref="synthetic")
    upstream = _product(
        x=(.5, 1.5, 3.5, 7., 13.), y=(1., 4., 2., 7., 1e-25),
        bin_edges=(.2, 1., 2., 5., 10., 18.) if binned else None,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE if binned else SpectrumOrdinateBasis.POINT_SAMPLE,
    ).spectrum
    full = transport_catima_primary(upstream, model, shield, source_mass_parameter_u=55.8)
    cropped = transport_catima_primary(upstream, model, shield, source_mass_parameter_u=55.8,
                                       output_edges=(1., 2.5, 6.))
    assert cropped.ledger.represented_integral < full.ledger.represented_integral
    for left, right in zip(GRID, GRID[1:]):
        assert full.integral_on_exit(left, right) == cropped.integral_on_exit(left, right)
    edges = (1., 1.5, 2., 2.5, 3.)
    fast = convert_primary_electronic_let(full, let_edges=edges, provenance=PROVENANCE)
    direct = convert_primary_electronic_let(cropped, let_edges=edges, provenance=PROVENANCE)
    assert fast.ledger == direct.ledger
    assert fast.spectrum.y == direct.spectrum.y


def test_split_cell_uses_source_slope_not_the_output_histogram() -> None:
    # Al removes 1 MeV/A. Si LET = E on [1, 2]. The incoming density is 2E.
    native = tuple(replace(row, stopping_electronic_mev_cm2_g=1000.)
                   if row.material_z == 14 and row.energy_mev_per_nucleon == 1. else row
                   for row in rows())
    model = CatimaIonStoppingTable.from_rows(native, right_limit_al=guard(), dataset_ref="synthetic")
    source = _product(x=(2., 2.5, 3.), y=(4., 5., 6.)).spectrum
    result = transport_catima_primary(source, model, 1., source_mass_parameter_u=55.8)
    assert result.integral_on_exit(1., 2.) == pytest.approx(5.)
    let = convert_primary_electronic_let(result, let_edges=(1., 1.5, 2.), provenance=PROVENANCE)
    assert let.spectrum.y == pytest.approx((4.5, 5.5), abs=1e-13)


def test_bin_average_input_keeps_piecewise_constant_original_measure() -> None:
    upstream = _product(x=(1.5, 4., 8.), y=(1., 3., 2.),
                        bin_edges=(1., 2., 6., 10.),
                        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE).spectrum
    result = transport_catima_primary(upstream, table(), 1., source_mass_parameter_u=55.8,
                                      output_edges=(1., 3., 5., 9.))
    assert result.ledger.source_integral == pytest.approx(21.)
    assert result.ledger.unresolved_low_residual_integral == pytest.approx(.01)
    assert result.ledger.below_output_window_integral == pytest.approx(.99)
    assert result.spectrum.y == pytest.approx((3., 3., 2.))
    assert result.ledger.represented_integral == pytest.approx(20.)


def test_positive_shield_below_represented_energy_loss_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive loss"):
        transport_catima_primary(_product().spectrum, table(), 1e-100, source_mass_parameter_u=55.8)


@pytest.mark.parametrize("value", [-1., float("nan"), inf, True])
def test_invalid_shield_rejected(value: Any) -> None:
    with pytest.raises(ValueError):
        transport_catima_primary(_product().spectrum, table(), value, source_mass_parameter_u=55.8)


@pytest.mark.parametrize("field,value", [
    ("z", True), ("z", 1), ("material_z", True), ("material_z", 6),
    ("mass_parameter_u", True), ("mass_parameter_u", 25.),
    ("energy_mev_per_nucleon", 0.), ("energy_mev_per_nucleon", inf),
    ("stopping_electronic_mev_cm2_g", float("nan")),
    ("stopping_nuclear_mev_cm2_g", -1.), ("stopping_radiative_mev_cm2_g", -1.),
])
def test_invalid_rows_rejected(field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        replace(rows()[0], **{field: value})


@pytest.mark.parametrize("change", ["missing_guard", "guard_energy", "guard_target", "guard_mass",
                                     "missing_si", "duplicate", "missing_boundary", "missing_end",
                                     "guard_in_grid", "si_grid_mismatch", "metadata"])
def test_malformed_table_cannot_hide_or_smear_transition(change: str) -> None:
    supplied, right, reference = rows(), guard(), "synthetic"
    if change == "missing_guard":
        right = None  # type: ignore[assignment]
    elif change == "guard_energy":
        right = replace(right, energy_mev_per_nucleon=50001.)
    elif change == "guard_target":
        right = replace(right, material_z=14)
    elif change == "guard_mass":
        right = replace(right, mass_parameter_u=56.)
    elif change == "missing_si":
        supplied = tuple(row for row in supplied if row.material_z == 13)
    elif change == "duplicate":
        supplied = (*supplied, supplied[-1])
    elif change == "missing_boundary":
        supplied = tuple(row for row in supplied if row.energy_mev_per_nucleon != 50000.)
    elif change == "missing_end":
        supplied = tuple(row for row in supplied if row.energy_mev_per_nucleon != 100000.)
    elif change == "guard_in_grid":
        supplied = tuple(sorted((*supplied, right, replace(right, material_z=14)),
                                key=lambda row: (row.material_z, row.energy_mev_per_nucleon)))
    elif change == "si_grid_mismatch":
        supplied = supplied[:-1]
    else:
        reference = " "
    with pytest.raises(ValueError):
        CatimaIonStoppingTable.from_rows(supplied, right_limit_al=right, dataset_ref=reference)


@pytest.mark.parametrize("trace", [(), ("56",), ("nan",), ("55.8", "56")])
def test_missing_or_conflicting_literal_mass_trace_fails(trace: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        transport_catima_primary(_product(trace=trace).spectrum, table(), 1., source_mass_parameter_u=55.8)


@pytest.mark.parametrize("value", [-1., float("nan"), inf, True, 1000000.])
def test_unbounded_or_nonfinite_range_lookup_rejected(value: Any) -> None:
    model = table()
    with pytest.raises(ValueError):
        model.range_at_energy(value)
    with pytest.raises(ValueError):
        model.energy_at_range(value)


def test_zero_shield_rebinning_and_mass_rounding_are_rejected() -> None:
    with pytest.raises(ValueError, match="identity"):
        transport_catima_primary(_product().spectrum, table(), 0., source_mass_parameter_u=55.8,
                                 output_edges=(1., 2., 3.))
    with pytest.raises(ValueError, match="masses"):
        transport_catima_primary(_product().spectrum, table(), 1., source_mass_parameter_u=56.)
