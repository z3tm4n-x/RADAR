"""Stage 4.5: zero Al preserves energy, not necessarily Si coverage or release status."""

from dataclasses import replace
from math import inf, nan, nextafter

import pytest

from radar.core.spectra import ParticleSpecies, Spectrum1D
from radar.core.types import (
    LetSpectrumRole,
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.erb.model import _erb_spectrum
from radar.erb.shielding import (
    calculate_erb_electron_shielding_spectrum,
    calculate_erb_proton_shielding_spectrum,
)
from radar.gcr.pipeline_shielding import calculate_gcr_shielding_let_products_for_thickness
from radar.pipelines.catima_hze import CatimaHzePipelineResult
from radar.sep.pipeline_shielding import calculate_sep_shielding_let_products_for_thickness
from radar.shielding.electron_al import shield_electron_spectrum_primary_through_al
from radar.shielding.let_combined import combine_hze_let_spectra, combine_let_spectra
from test_catima_hze_pipeline import options
from test_electron_al_table import _electron_spectrum, _range_table
from test_gcr_pipeline_shielding import _tables
from test_srim_hze_pipeline import _product


def _zero_identity(
    before: Spectrum1D, after: Spectrum1D, *, catima_ref: str | None = None,
) -> None:
    for field in (
        "x", "y", "x_unit", "y_unit", "axis_kind", "bin_edges", "ordinate_basis",
        "particle", "species", "source", "quantity", "angular_basis", "temporal_basis",
        "assessment_mode", "mission_duration_s", "let_role",
    ):
        assert getattr(before, field) == getattr(after, field), field
    assert before.location is SpectrumLocation.ON_ORBIT and before.shielding is None
    assert after.location is SpectrumLocation.BEHIND_SHIELD
    assert after.shielding is not None and after.shielding.material in ("Al", "aluminium")
    assert after.shielding.areal_density_g_cm2 == 0
    assert after.shielding.areal_density_unit is Unit.THICKNESS
    history = before.transformation_chain
    assert after.transformation_chain[:len(history)] == history
    assert len(after.transformation_chain) > len(history)
    assert before.model_reference is not None and after.model_reference is not None
    assert before.model_reference.document_refs == after.model_reference.document_refs
    expected = before.model_reference.dataset_refs
    if catima_ref is not None:
        expected += (catima_ref,)
    assert after.model_reference.dataset_refs == expected


@pytest.mark.parametrize("peak", [False, True])
@pytest.mark.parametrize("bins", [False, True], ids=["point_samples", "native_bins"])
@pytest.mark.parametrize("particle", [Particle.PROTON, Particle.ELECTRON])
def test_erb_zero_keeps_coverage_gaps_and_no_transport_data(
    peak: bool, bins: bool, particle: Particle,
) -> None:
    # Nonuniform grid, internal zero and both endpoints outside the mock proton table.
    # No electron range table is present. Neither limitation matters for zero Al.
    source = _erb_spectrum(
        energies_mev=(0.5, 2., 500.), values=(1., 0., 3.),
        bin_edges=(0.1, 1., 5., 600.) if bins else None,
        quantity=(SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if peak
                  else SpectrumQuantity.DIFFERENTIAL_FLUENCE),
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        particle=particle, model="synthetic_erb", mission_seconds=157788000.,
        product_kind=(RadiationProductKind.MAXIMUM_FLUX if peak
                      else RadiationProductKind.MISSION_FLUENCE),
        version="1", document_refs=("test",), dataset_refs=("orbit",),
        transformation_name="orbit", completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("partial orbit coverage",),
    )
    tables = _tables()
    assert tables.electron_al_range is None
    outputs: tuple[Spectrum1D, ...]
    if particle is Particle.ELECTRON:
        outputs = (calculate_erb_electron_shielding_spectrum(
            spectrum=source, tables=tables, thickness_g_cm2=0.,
        ).primary,)
        # A requested positive-depth display grid must not trigger transport at zero.
        for table in (None, _range_table()):
            output = shield_electron_spectrum_primary_through_al(
                spectrum=source, table=table, thickness_g_cm2=0., output_energy_mev=(1.5, 10., 80.),
            )
            _zero_identity(source, output)
            assert output.incomplete_reasons == source.incomplete_reasons
            trace = dict(output.transformation_chain[-1].parameters)
            assert trace["output_grid_policy"] == "zero_shield_preserves_source_grid"
    else:
        result = calculate_erb_proton_shielding_spectrum(
            spectrum=source, tables=tables, thickness_g_cm2=0.,
        )
        outputs = (result.primary, result.primary_survived, result.total)
        assert result.secondary.x == source.x and result.secondary.bin_edges == source.bin_edges
        assert result.secondary.y == (0., 0., 0.)
    for output in outputs:
        _zero_identity(source, output)
        assert output.completeness is SpectrumCompleteness.INCOMPLETE
        assert output.incomplete_reasons == source.incomplete_reasons


@pytest.mark.parametrize("grid", [
    (), (1.,), (0., 1.), (1., 1.), (2., 1.), (True, 2.), (nan, 2.), (1., inf),
    (1., nextafter(1., inf)), (1e-300, 1e300), [1., 2.],
])
def test_zero_electron_shield_rejects_invalid_explicit_grid_before_identity(
    grid: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="grid|centers|edges"):
        shield_electron_spectrum_primary_through_al(
            spectrum=_electron_spectrum(), table=None, thickness_g_cm2=0., output_energy_mev=grid,
        )


@pytest.mark.parametrize("source", [RadiationSource.SEP, RadiationSource.GCR])
@pytest.mark.parametrize("peak", [False, True])
def test_zero_catima_mixture_preserves_energy_but_maps_only_supported_ions(
    source: RadiationSource, peak: bool,
) -> None:
    # Fe: 400 * .005 = 2 below the Si table, 9 * 1 = 9 on the LET plateau at 2.
    # Ni lacks a table. The much larger proton signal must never enter direct LET.
    iron = _product(
        source=source, peak=peak, x=(.0075, .505, 1.5), y=(400., 0., 9.),
        bin_edges=(.005, .01, 1., 2.), ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
    )
    nickel = _product(source=source, peak=peak, species=ParticleSpecies("Ni", 28, 58),
                      trace=("58.7",))
    proton = _product(
        source=source, peak=peak, particle=Particle.PROTON, species=ParticleSpecies("p", 1, 1),
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY, x_unit=Unit.MEV, trace=("1",),
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        y=(150., 0., 250.),
    )
    calculate = (calculate_sep_shielding_let_products_for_thickness if source is RadiationSource.SEP
                 else calculate_gcr_shielding_let_products_for_thickness)
    result = calculate(products=(proton, iron, nickel), tables=_tables(),
                       thickness_g_cm2=0., hze_transport=options())
    assert len(result.shielded_products) == 3
    by_z = {p.spectrum.species.atomic_number: p for p in result.shielded_products
            if p.spectrum.species is not None}
    assert isinstance(result.hze_transport_result, CatimaHzePipelineResult)
    fe, ni = result.hze_transport_result.cases
    assert fe.transport is not None and fe.let_result is not None
    for product in (iron, nickel, proton):
        assert product.spectrum.species is not None
        z = product.spectrum.species.atomic_number
        assert by_z[z].kind == product.kind
        _zero_identity(product.spectrum, by_z[z].spectrum,
                       catima_ref=fe.transport.table.dataset_ref if z == 26 else None)
    assert result.proton_by_kind[proton.kind].secondary.y == (0., 0., 0.)
    assert ni.let_product is None and ni.energy_product is not None
    assert ni.energy_product.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
    assert fe.transport.ledger.supported_exit_integral == 11.
    assert fe.let_result.ledger.outside_si_domain_integral == 2.
    assert fe.let_result.ledger.mapped_integral == 9.
    aggregate, = result.let_products
    spectrum = aggregate.spectrum
    assert spectrum.let_role is LetSpectrumRole.HZE_DIRECT_ION
    assert spectrum.particle is Particle.HZE
    assert spectrum.species is not None and spectrum.species.is_aggregate
    assert spectrum.assessment_mode is iron.spectrum.assessment_mode
    assert spectrum.temporal_basis is iron.spectrum.temporal_basis
    assert spectrum.mission_duration_s == iron.spectrum.mission_duration_s
    assert spectrum.y_unit is (Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE)
    assert spectrum.bin_edges == (0., 1., 3., 10.)
    assert spectrum.y == (0., 4.5, 0.) and spectrum.integral_conserved() == 9.
    assert spectrum.completeness is SpectrumCompleteness.INCOMPLETE
    assert any("unavailable for Z=28" in r for r in spectrum.incomplete_reasons)
    assert any("outside CATIMA Si" in r for r in spectrum.incomplete_reasons)


def test_diagnostic_protons_must_not_enter_direct_let() -> None:
    iron = _product()
    assert iron.spectrum.assessment_mode is not None
    case, = options().calculate(
        products=(iron,), thicknesses_g_cm2=(0.,), assessment_mode=iron.spectrum.assessment_mode,
    ).cases
    assert case.let_product is not None
    ion = case.let_product.spectrum
    proton = replace(
        ion, particle=Particle.PROTON, species=ParticleSpecies("p", 1, 1),
        let_role=LetSpectrumRole.PROTON_DIAGNOSTIC, y=(100., 100., 100.),
    )
    mixed = combine_let_spectra(spectra=(ion, proton))
    assert mixed.let_role is LetSpectrumRole.MIXED_DIAGNOSTIC
    assert mixed.integral_conserved() == 1140.
    for rejected in (proton, mixed):
        with pytest.raises(ValueError):
            combine_hze_let_spectra(hze_let_spectra=(ion, rejected))
        for particle, role in (
            (Particle.HZE, LetSpectrumRole.HZE_DIRECT_ION),
            (None, LetSpectrumRole.HZE_DIRECT_ION),
            (Particle.HZE, LetSpectrumRole.HZE_SPECIES),
        ):
            with pytest.raises(ValueError):
                combine_let_spectra(spectra=(ion, rejected), particle=particle, let_role=role)
    with pytest.raises(ValueError):
        combine_hze_let_spectra(hze_let_spectra=(ion, replace(proton, particle=Particle.HZE)))
