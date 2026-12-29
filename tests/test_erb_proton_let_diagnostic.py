from dataclasses import replace
import json
from math import nextafter

import pytest

from radar.core.spectra import ShieldingDescriptor, Spectrum1D
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit
from radar.erb.output_tables import erb_proton_let_output_table
from radar.erb.proton_let import calculate_erb_proton_let_diagnostic
from radar.erb.shielding import ErbProtonShieldingResult
from radar.shielding.proton_si_let import ProtonSiLetTable


def _energy(peak: bool = False) -> Spectrum1D:
    return Spectrum1D(
        x=(0.5, 3.0, 11.0),
        y=(2.0, 4.0, 6.0),
        bin_edges=(0.25, 2.0, 6.0, 12.0),
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
        x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        quantity=(
            SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
            if peak
            else SpectrumQuantity.DIFFERENTIAL_FLUENCE
        ),
        source=RadiationSource.ERB,
        particle=Particle.PROTON,
        model="test_after_al",
        location=SpectrumLocation.BEHIND_SHIELD,
        temporal_basis=TemporalBasis.SOURCE_MAXIMUM if peak else TemporalBasis.MISSION_TOTAL,
        assessment_mode=AssessmentMode.PEAK if peak else AssessmentMode.CUMULATIVE,
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("upstream",),
    )


def _table(low: float, high: float) -> ProtonSiLetTable:
    return ProtonSiLetTable((low, high), (8.0, 1.0), (8.0, 1.0), (0.0, 0.0))


@pytest.mark.parametrize("peak", [False, True])
def test_clips_straddling_energy_bin_at_silicon_support_and_preserves_input_counts(peak):
    energy = _energy(peak)
    diagnostic = calculate_erb_proton_let_diagnostic(energy, _table(1.0, 8.0))
    spectrum = diagnostic.spectrum
    assert spectrum is not None
    assert diagnostic.covered_energy_integral == 1 * 2 + 4 * 4 + 2 * 6
    assert diagnostic.omitted_energy_integral == 0.75 * 2 + 4 * 6
    assert spectrum.integral_conserved() == pytest.approx(30.0)
    assert spectrum.integral_conserved() + diagnostic.omitted_energy_integral == pytest.approx(
        energy.integral_conserved()
    )
    assert diagnostic.reasons[0] == "upstream"
    assert any("only the overlap" in r for r in diagnostic.reasons)
    assert spectrum.temporal_basis is energy.temporal_basis
    assert spectrum.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
    assert spectrum.y_unit is (
        Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE
    )


def test_full_support_and_single_surviving_bin():
    energy = _energy()
    diagnostic = calculate_erb_proton_let_diagnostic(energy, _table(0.125, 14.0))
    assert diagnostic.spectrum is not None
    assert diagnostic.spectrum.integral_conserved() == pytest.approx(energy.integral_conserved())
    assert diagnostic.omitted_energy_integral == 0
    assert not any("only the overlap" in r for r in diagnostic.reasons)
    one = calculate_erb_proton_let_diagnostic(energy, _table(2.5, 3.5))
    assert one.spectrum is not None
    assert one.spectrum.integral_conserved() == pytest.approx(4.0)


@pytest.mark.parametrize("peak", [False, True])
def test_touching_domain_has_no_rows_not_a_zero_histogram(peak):
    energy = _energy(peak)
    # Touching at the final edge is zero overlap, unlike an isolated zero input density.
    diagnostic = calculate_erb_proton_let_diagnostic(energy, _table(12.0, 14.0))
    assert diagnostic.spectrum is None
    assert diagnostic.covered_energy_integral == 0
    assert diagnostic.omitted_energy_integral == energy.integral_conserved()
    thickness = 0.123456789012345
    shielding = ErbProtonShieldingResult(energy, energy, energy, energy, thickness, True, True)
    output = erb_proton_let_output_table(shielding, diagnostic)
    meta = dict(output.metadata)
    assert not output.rows
    assert meta["availability"] == "unavailable"
    assert float(meta["shielding_areal_density_g_cm2"]) == thickness
    assert meta["completeness"] == "incomplete"
    assert json.loads(meta["incomplete_reasons"]) == list(diagnostic.reasons)
    assert (
        output.columns[1].unit
        == (Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE).value
    )


def test_zero_density_is_represented_only_on_covered_domain():
    diagnostic = calculate_erb_proton_let_diagnostic(
        replace(_energy(), y=(0.0, 0.0, 0.0)),
        _table(2.5, 3.5),
    )
    assert diagnostic.spectrum is not None and not any(diagnostic.spectrum.y)
    assert diagnostic.reasons  # numerical zero does not authorize normative release


def test_positive_overlap_needs_no_representable_interior_lookup_point():
    # This intersection is one energy ULP wide, with constant density 4.
    hi = nextafter(3.0, 4.0)
    diagnostic = calculate_erb_proton_let_diagnostic(_energy(), _table(3.0, hi))
    expected = 4 * (hi - 3.0)
    assert diagnostic.covered_energy_integral == expected
    spectrum = diagnostic.spectrum
    assert spectrum is not None and spectrum.bin_edges is not None
    assert spectrum.integral_conserved() == pytest.approx(expected, rel=5e-14, abs=0)
    # A single linear Si segment maps a constant energy density uniformly.
    for left, right, y in zip(spectrum.bin_edges, spectrum.bin_edges[1:], spectrum.y):
        width = min(right, 8.) - max(left, 1.)
        assert y*(right-left) == pytest.approx(expected * width / 7., rel=5e-14, abs=0)


@pytest.mark.parametrize("peak", [False, True])
def test_zero_al_point_input_integrates_between_nodes_only(peak: bool) -> None:
    # j(E)=2E on [1,11]. Si covers only [3,7] and L(E)=8-E.
    energy = replace(
        _energy(peak), x=(1., 11.), y=(2., 22.), bin_edges=None,
        ordinate_basis=SpectrumOrdinateBasis.POINT_SAMPLE, shielding=ShieldingDescriptor("Al", 0.),
    )
    table = ProtonSiLetTable((3., 7.), (5., 1.), (5., 1.), (0., 0.))
    diagnostic = calculate_erb_proton_let_diagnostic(energy, table)
    assert diagnostic.covered_energy_integral == pytest.approx(40.)
    assert diagnostic.omitted_energy_integral == pytest.approx(80.)
    spectrum = diagnostic.spectrum
    assert spectrum is not None and spectrum.bin_edges is not None
    assert spectrum.temporal_basis is energy.temporal_basis
    for left, right, y in zip(spectrum.bin_edges, spectrum.bin_edges[1:], spectrum.y):
        a, b = 8. - min(right, 5.), 8. - max(left, 1.)
        assert y*(right-left) == pytest.approx(b*b-a*a, rel=1e-12, abs=0)
    for shield in (ShieldingDescriptor("Al", 1.), ShieldingDescriptor("Si", 0.)):
        assert calculate_erb_proton_let_diagnostic(replace(energy, shielding=shield), table).spectrum is None


def test_input_domain_and_quantity_are_not_silently_reinterpreted():
    energy = _energy()
    table = _table(1.0, 8.0)
    diagnostic = calculate_erb_proton_let_diagnostic(
        replace(energy, bin_edges=None, ordinate_basis=SpectrumOrdinateBasis.POINT_SAMPLE),
        table,
    )
    assert diagnostic.spectrum is None and diagnostic.covered_energy_integral is None
    with pytest.raises(ValueError, match="behind-shield"):
        calculate_erb_proton_let_diagnostic(
            replace(energy, location=SpectrumLocation.ON_ORBIT), table
        )
    with pytest.raises(ValueError, match="maximum flux or mission fluence"):
        calculate_erb_proton_let_diagnostic(replace(energy, y_unit=Unit.DIFFERENTIAL_FLUX), table)
