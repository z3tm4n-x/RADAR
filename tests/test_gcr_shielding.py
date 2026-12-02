import pytest

from dataclasses import replace

from radar.core.products import SpectrumProduct
from radar.core.spectra import ModelReference, ParticleSpecies, Spectrum1D
from radar.core.types import (
    AssessmentMode,
    LetSpectrumRole,
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumLocation,
    SpectrumCompleteness,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit
from radar.gcr.shielding import (
    GCR_HZE_FRAGMENTATION_NOT_INCLUDED,
    GCR_HZE_NUCLEAR_ATTENUATION_NOT_INCLUDED,
    GCR_NO_HIDDEN_4PI,
    GCR_PROTON_AL_SHIELDING_MODEL,
    GCR_PROTON_NONELASTIC_SURVIVAL_OMITTED_REASON,
    GCR_PROTON_SECONDARY_OMITTED_REASON,
    GcrLetProductsResult,
    calculate_gcr_combined_let_product,
    calculate_gcr_hze_shielding_product,
    calculate_gcr_hze_shielding_spectrum,
    calculate_gcr_let_products,
    calculate_gcr_proton_shielding_product,
    calculate_gcr_proton_shielding_spectrum,
    calculate_gcr_shielding_products,
    gcr_hze_charge_number_from_product,
)
from radar.shielding.hze_al import HzeAlRangeTable
from radar.shielding.hze_si_let import HzeSiLetTable
from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.proton_al_secondary import (
    Al27CrossSectionTable,
    SecondaryProtonKernel,
    SecondaryProtonProductDistribution,
)
from radar.shielding.proton_al_survival import Al27NonelasticCrossSectionTable
from radar.shielding.proton_si_let import ProtonSiLetTable
from radar.shielding.resources import ShieldingNormativeTables


def _proton_al_table() -> ProtonAlRangeEnergyTable:
    return ProtonAlRangeEnergyTable(
        energy_mev=(1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
        range_g_cm2=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
        stopping_mev_cm2_g=(100.0, 80.0, 60.0, 40.0, 30.0, 20.0),
    )


def _proton_si_table() -> ProtonSiLetTable:
    return ProtonSiLetTable(
        energy_mev=(1.0, 10.0, 30.0, 100.0, 300.0),
        let_total_mev_cm2_mg=(12.0, 8.0, 5.0, 2.0, 1.0),
        let_electronic_mev_cm2_mg=(10.0, 7.0, 4.0, 1.5, 0.8),
        let_nuclear_mev_cm2_mg=(2.0, 1.0, 1.0, 0.5, 0.2),
    )


def _hze_al_table() -> HzeAlRangeTable:
    return HzeAlRangeTable(
        z=26,
        symbol="Fe",
        mass_number=56.0,
        mass_to_charge=56.0 / 26.0,
        energy_mev_per_nucleon=(1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
        range_g_cm2=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
    )


def _hze_si_table() -> HzeSiLetTable:
    return HzeSiLetTable(
        z=26,
        symbol="Fe",
        mass_number=56.0,
        mass_to_charge=56.0 / 26.0,
        energy_mev_per_nucleon=(1.0, 10.0, 30.0, 100.0, 300.0),
        let_total_mev_cm2_mg=(120.0, 90.0, 60.0, 25.0, 12.0),
        let_electronic_mev_cm2_mg=(100.0, 75.0, 50.0, 20.0, 10.0),
        let_nuclear_mev_cm2_mg=(20.0, 15.0, 10.0, 5.0, 2.0),
    )


def _secondary_kernel(*, sigma_barn: float = 0.0) -> SecondaryProtonKernel:
    product = SecondaryProtonProductDistribution(
        mt=5,
        product_index=0,
        incident_energy_mev=(1.0, 300.0),
        yield_value=(1.0, 1.0),
        emitted_energy_mev_by_incident=((1.0, 300.0), (1.0, 300.0)),
        pdf_per_mev_by_incident=((1.0e-3, 1.0e-3), (1.0e-3, 1.0e-3)),
    )
    xs = Al27CrossSectionTable(
        mt=5,
        energy_mev=(1.0, 300.0),
        sigma_barn=(sigma_barn, sigma_barn),
    )

    return SecondaryProtonKernel(
        products=(product,),
        cross_sections_by_mt={5: xs},
    )


def _tables(
    *,
    survival_sigma_barn: float = 0.0,
    secondary_sigma_barn: float = 0.0,
) -> ShieldingNormativeTables:
    return ShieldingNormativeTables(
        proton_al_range=_proton_al_table(),
        proton_si_let=_proton_si_table(),
        hze_al_ranges_by_z={26: _hze_al_table()},
        hze_si_let_by_z={26: _hze_si_table()},
        al27_nonelastic_xs=Al27NonelasticCrossSectionTable(
            mt=3,
            energy_mev=(1.0, 300.0),
            sigma_barn=(survival_sigma_barn, survival_sigma_barn),
        ),
        secondary_proton_kernel=_secondary_kernel(sigma_barn=secondary_sigma_barn),
    )


def _gcr_product(
    *,
    particle: Particle,
    model: str,
    kind: RadiationProductKind = RadiationProductKind.MEAN_FLUX,
    quantity: SpectrumQuantity = SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
    y_unit: Unit = Unit.DIFFERENTIAL_FLUX,
    y: tuple[float, ...] = (10.0, 10.0, 10.0),
    source: RadiationSource = RadiationSource.GCR,
) -> SpectrumProduct:
    return SpectrumProduct(
        kind=kind,
        spectrum=Spectrum1D(
            x=(10.0, 30.0, 100.0),
            y=y,
            x_unit=Unit.MEV,
            y_unit=y_unit,
            quantity=quantity,
            particle=particle,
            source=source,
            model=model,
        ),
        label="GCR test product",
    )


def _proton_product(
    *,
    kind: RadiationProductKind = RadiationProductKind.MEAN_FLUX,
    quantity: SpectrumQuantity = SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
    y_unit: Unit = Unit.DIFFERENTIAL_FLUX,
) -> SpectrumProduct:
    return _gcr_product(
        particle=Particle.PROTON,
        model="gost_gcr_source_outside_magnetosphere:H:total:mission_products:mean_flux",
        kind=kind,
        quantity=quantity,
        y_unit=y_unit,
    )


def _hze_product(
    *,
    kind: RadiationProductKind = RadiationProductKind.MEAN_FLUX,
    quantity: SpectrumQuantity = SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
    y_unit: Unit = Unit.DIFFERENTIAL_FLUX,
) -> SpectrumProduct:
    return _gcr_product(
        particle=Particle.HZE,
        model="gost_gcr_source_outside_magnetosphere:Fe:total:mission_products:mean_flux",
        kind=kind,
        quantity=quantity,
        y_unit=y_unit,
    )


def test_gcr_proton_shielding_zero_thickness_preserves_total_spectrum() -> None:
    result = calculate_gcr_proton_shielding_spectrum(
        spectrum=_proton_product().spectrum,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    assert result.primary.y == pytest.approx((10.0, 10.0, 10.0))
    assert result.primary_survived.y == pytest.approx((10.0, 10.0, 10.0))
    assert result.secondary.y == pytest.approx((0.0, 0.0, 0.0))
    assert result.total.y == pytest.approx((10.0, 10.0, 10.0))
    assert result.total.source is RadiationSource.GCR
    assert GCR_PROTON_AL_SHIELDING_MODEL in result.total.model
    assert GCR_NO_HIDDEN_4PI in result.total.model


def test_gcr_zero_thickness_omitted_operators_are_exact_and_not_blocking() -> None:
    source = _proton_product().spectrum
    result = calculate_gcr_proton_shielding_spectrum(
        spectrum=source,
        tables=_tables(),
        thickness_g_cm2=0.0,
        include_nonelastic_survival=False,
        include_secondary_protons=False,
    )

    assert result.total.y == source.y
    assert result.total.incomplete_reasons == source.incomplete_reasons


@pytest.mark.parametrize(
    ("include_nonelastic_survival", "include_secondary_protons", "reason"),
    (
        (False, True, GCR_PROTON_NONELASTIC_SURVIVAL_OMITTED_REASON),
        (True, False, GCR_PROTON_SECONDARY_OMITTED_REASON),
    ),
)
def test_gcr_positive_thickness_omitted_proton_operator_is_incomplete(
    include_nonelastic_survival: bool,
    include_secondary_protons: bool,
    reason: str,
) -> None:
    result = calculate_gcr_proton_shielding_spectrum(
        spectrum=_proton_product().spectrum,
        tables=_tables(),
        thickness_g_cm2=1.0,
        include_nonelastic_survival=include_nonelastic_survival,
        include_secondary_protons=include_secondary_protons,
        secondary_depth_steps=4,
    )

    assert result.total.completeness is SpectrumCompleteness.INCOMPLETE
    assert reason in result.total.incomplete_reasons


def test_gcr_omitted_secondary_uses_behind_shield_metadata() -> None:
    source = replace(
        _proton_product().spectrum,
        location=SpectrumLocation.ON_ORBIT,
    )

    result = calculate_gcr_proton_shielding_spectrum(
        spectrum=source,
        tables=_tables(),
        thickness_g_cm2=1.0,
        include_secondary_protons=False,
    )

    assert result.secondary.y == (0.0, 0.0, 0.0)
    assert result.secondary.location is SpectrumLocation.BEHIND_SHIELD
    assert result.secondary.shielding is not None
    assert result.secondary.shielding.material == "aluminium"
    assert result.secondary.shielding.areal_density_g_cm2 == pytest.approx(1.0)
    assert result.secondary.transformation_chain[-1].name == "secondary_protons_omitted"
    assert result.total.location is SpectrumLocation.BEHIND_SHIELD


def test_gcr_proton_shielding_product_preserves_maximum_flux_semantics() -> None:
    product = _proton_product(
        kind=RadiationProductKind.MAXIMUM_FLUX,
        quantity=SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
    )

    shielded = calculate_gcr_proton_shielding_product(
        product=product,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    assert shielded.kind is RadiationProductKind.MAXIMUM_FLUX
    assert shielded.spectrum.quantity is SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
    assert shielded.spectrum.y_unit is Unit.DIFFERENTIAL_FLUX
    assert shielded.spectrum.source is RadiationSource.GCR


def test_gcr_hze_shielding_product_uses_symbol_tag_and_records_limitations() -> None:
    product = _hze_product()

    assert gcr_hze_charge_number_from_product(product) == 26

    shielded = calculate_gcr_hze_shielding_product(
        product=product,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    assert shielded.kind is RadiationProductKind.MEAN_FLUX
    assert shielded.spectrum.particle is Particle.HZE
    assert shielded.spectrum.source is RadiationSource.GCR
    assert shielded.spectrum.y == pytest.approx(product.spectrum.y)
    assert "Z26_Fe" in shielded.spectrum.model
    assert GCR_HZE_NUCLEAR_ATTENUATION_NOT_INCLUDED in shielded.spectrum.model
    assert GCR_HZE_FRAGMENTATION_NOT_INCLUDED in shielded.spectrum.model


def test_gcr_hze_zero_thickness_inherits_only_source_blockers_and_provenance() -> None:
    source = replace(
        _hze_product().spectrum,
        model_reference=ModelReference(
            name="source",
            version="test",
            dataset_refs=("source/hze.csv",),
        ),
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("source pending",),
    )

    result = calculate_gcr_hze_shielding_spectrum(
        z=26,
        spectrum=source,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    assert result.spectrum.incomplete_reasons == source.incomplete_reasons
    assert result.spectrum.model_reference is not None
    assert result.spectrum.model_reference.dataset_refs == ("source/hze.csv",)


def test_gcr_hze_zero_shield_without_table_is_typed_identity() -> None:
    source = replace(
        _hze_product().spectrum,
        x_unit=Unit.MEV_PER_NUCLEON,
        y_unit=Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY,
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY_PER_NUCLEON,
        species=ParticleSpecies(symbol="U", atomic_number=92, mass_number=238),
        model_reference=ModelReference(
            name="source",
            version="test",
            dataset_refs=("source/u.csv",),
        ),
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("source pending",),
    )

    result = calculate_gcr_hze_shielding_spectrum(
        z=92,
        spectrum=source,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    assert result.symbol == "U"
    assert result.spectrum.x == source.x
    assert result.spectrum.y == source.y
    assert result.spectrum.location is SpectrumLocation.BEHIND_SHIELD
    assert result.spectrum.incomplete_reasons == source.incomplete_reasons
    assert result.spectrum.model_reference is not None
    assert result.spectrum.model_reference.dataset_refs == ("source/u.csv",)


def test_gcr_hze_positive_shield_without_table_is_rejected() -> None:
    source = replace(
        _hze_product().spectrum,
        species=ParticleSpecies(symbol="U", atomic_number=92, mass_number=238),
    )

    with pytest.raises(ValueError, match="Z=92"):
        calculate_gcr_hze_shielding_spectrum(
            z=92,
            spectrum=source,
            tables=_tables(),
            thickness_g_cm2=0.1,
        )


def test_gcr_shielding_products_handles_proton_and_hze_products() -> None:
    proton = _proton_product()
    hze = _hze_product()

    shielded = calculate_gcr_shielding_products(
        products=(proton, hze),
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    assert len(shielded) == 2
    assert shielded[0].kind is RadiationProductKind.MEAN_FLUX
    assert shielded[0].spectrum.particle is Particle.PROTON
    assert shielded[1].kind is RadiationProductKind.MEAN_FLUX
    assert shielded[1].spectrum.particle is Particle.HZE


def test_gcr_combined_let_product_builds_mean_let_flux() -> None:
    proton = calculate_gcr_proton_shielding_spectrum(
        spectrum=_proton_product().spectrum,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )
    hze = calculate_gcr_hze_shielding_spectrum(
        z=26,
        spectrum=_hze_product().spectrum,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    let_product = calculate_gcr_combined_let_product(
        proton=proton,
        hze_by_z={26: hze},
        tables=_tables(),
        let_centers=(1.0, 10.0, 100.0),
    )

    assert let_product.kind is RadiationProductKind.MEAN_LET_FLUX
    assert let_product.spectrum.quantity is SpectrumQuantity.LET_DIFFERENTIAL_FLUX
    assert let_product.spectrum.y_unit is Unit.DIFFERENTIAL_LET_FLUX
    assert let_product.spectrum.source is RadiationSource.GCR
    assert let_product.spectrum.particle is Particle.MIXED_ION
    assert let_product.spectrum.let_role is LetSpectrumRole.MIXED_DIAGNOSTIC
    assert sum(let_product.spectrum.y) > 0.0


def test_gcr_combined_let_product_builds_mission_let_fluence() -> None:
    proton_product = _proton_product(
        kind=RadiationProductKind.MISSION_FLUENCE,
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        y_unit=Unit.DIFFERENTIAL_FLUENCE,
    )
    hze_product = _hze_product(
        kind=RadiationProductKind.MISSION_FLUENCE,
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        y_unit=Unit.DIFFERENTIAL_FLUENCE,
    )
    proton = calculate_gcr_proton_shielding_spectrum(
        spectrum=proton_product.spectrum,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )
    hze = calculate_gcr_hze_shielding_spectrum(
        z=26,
        spectrum=hze_product.spectrum,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    let_product = calculate_gcr_combined_let_product(
        proton=proton,
        hze_by_z={26: hze},
        tables=_tables(),
        let_centers=(1.0, 10.0, 100.0),
    )

    assert let_product.kind is RadiationProductKind.MISSION_LET_FLUENCE
    assert let_product.spectrum.quantity is SpectrumQuantity.LET_DIFFERENTIAL_FLUENCE
    assert let_product.spectrum.y_unit is Unit.DIFFERENTIAL_LET_FLUENCE


def test_gcr_shielding_rejects_non_gcr_product() -> None:
    product = _gcr_product(
        particle=Particle.PROTON,
        model="sep_like_product",
        source=RadiationSource.SEP,
    )

    with pytest.raises(ValueError, match="GCR spectrum"):
        calculate_gcr_proton_shielding_product(
            product=product,
            tables=_tables(),
            thickness_g_cm2=0.0,
        )


def test_gcr_let_rejects_mismatched_energy_quantities() -> None:
    proton = calculate_gcr_proton_shielding_spectrum(
        spectrum=_proton_product().spectrum,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )
    hze = calculate_gcr_hze_shielding_spectrum(
        z=26,
        spectrum=_hze_product(
            kind=RadiationProductKind.MAXIMUM_FLUX,
            quantity=SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
        ).spectrum,
        tables=_tables(),
        thickness_g_cm2=0.0,
    )

    with pytest.raises(ValueError, match="same energy quantity"):
        calculate_gcr_combined_let_product(
            proton=proton,
            hze_by_z={26: hze},
            tables=_tables(),
            let_centers=(1.0, 10.0, 100.0),
        )


def _zero_al_analytic_let(
    mode: AssessmentMode, *, energy: tuple[float, float] = (1.0, 9.0),
    centers: tuple[float, ...] | None = (1.0, 4.0, 16.0),
    peak_let: float = 4.0,
) -> GcrLetProductsResult:
    """Two ions with j_Fe(E)=E, j_He(E)=2E and an interior maximum of L(E)."""
    cumulative = mode is AssessmentMode.CUMULATIVE
    quantity = (SpectrumQuantity.DIFFERENTIAL_FLUENCE if cumulative
                else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX)
    proton_source = replace(
        _proton_product(
            kind=RadiationProductKind.MISSION_FLUENCE if cumulative else RadiationProductKind.MAXIMUM_FLUX,
            quantity=quantity, y_unit=Unit.DIFFERENTIAL_FLUENCE if cumulative else Unit.DIFFERENTIAL_FLUX,
        ).spectrum,
        assessment_mode=mode, mission_duration_s=12345.0 if cumulative else None,
        temporal_basis=TemporalBasis.MISSION_TOTAL if cumulative else TemporalBasis.SOURCE_MAXIMUM,
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY, species=ParticleSpecies("H", 1, 1),
        location=SpectrumLocation.ON_ORBIT, ordinate_basis=SpectrumOrdinateBasis.POINT_SAMPLE,
    )
    fe = replace(
        _hze_si_table(), energy_mev_per_nucleon=(2.0, 5.0, 8.0),
        let_total_mev_cm2_mg=(1.0, peak_let, 1.0), let_electronic_mev_cm2_mg=(1.0, peak_let, 1.0),
        let_nuclear_mev_cm2_mg=(0.0, 0.0, 0.0),
    )
    he = replace(fe, z=2, symbol="He", mass_number=4.0, mass_to_charge=2.0)
    tables = replace(_tables(), hze_si_let_by_z={26: fe, 2: he})
    hze = {}
    for table, factor in ((fe, 1.0), (he, 2.0)):
        source = replace(
            proton_source, particle=Particle.HZE, model=f"analytic:{table.symbol}",
            x=energy, y=tuple(factor * e for e in energy),
            x_unit=Unit.MEV_PER_NUCLEON,
            y_unit=(Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY if cumulative
                    else Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY),
            axis_kind=SpectrumAxisKind.KINETIC_ENERGY_PER_NUCLEON,
            species=ParticleSpecies(table.symbol, table.z, int(table.mass_number)),
        )
        hze[table.z] = calculate_gcr_hze_shielding_spectrum(
            z=table.z, spectrum=source, tables=tables, thickness_g_cm2=0.0,
        )
    proton = calculate_gcr_proton_shielding_spectrum(
        spectrum=proton_source, tables=tables, thickness_g_cm2=0.0,
    )
    return calculate_gcr_let_products(proton=proton, hze_by_z=hze, tables=tables, let_centers=centers)


def _let_counts(s: Spectrum1D) -> tuple[float, ...]:
    assert s.bin_edges is not None
    return tuple(y * (b - a) for y, a, b in zip(s.y, s.bin_edges[:-1], s.bin_edges[1:], strict=True))


@pytest.mark.parametrize("mode", (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE))
def test_zero_al_point_gcr_let_products_use_all_preimages_and_preserve_time_units(mode: AssessmentMode) -> None:
    products = _zero_al_analytic_let(mode)
    cumulative = mode is AssessmentMode.CUMULATIVE
    # L=E-1 on [2,5], then 9-E on [5,8]. With bin edge L=2 the first
    # bin contains [2,3] and [7,8], hence 2.5+7.5 counts for Fe, not zero
    # despite neither source endpoint being inside the table.
    for s, scale in ((products.hze_let_by_z[26], 1), (products.hze_let_by_z[2], 2),
                     (products.hze_aggregate_let, 3)):
        assert _let_counts(s) == pytest.approx((10*scale, 20*scale, 0))
        assert s.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
        assert s.x_unit is Unit.LET
        assert s.y_unit is (Unit.DIFFERENTIAL_LET_FLUENCE if cumulative else Unit.DIFFERENTIAL_LET_FLUX)
        assert s.quantity is (SpectrumQuantity.LET_DIFFERENTIAL_FLUENCE if cumulative
                              else SpectrumQuantity.LET_DIFFERENTIAL_FLUX)
        assert s.assessment_mode is mode
        assert s.mission_duration_s == (12345.0 if cumulative else None)
        assert s.completeness is SpectrumCompleteness.INCOMPLETE
        assert any("energy domain incomplete" in reason for reason in s.incomplete_reasons)
        assert any("quarantined" in reason for reason in s.incomplete_reasons)
        step = s.transformation_chain[-1]
        ledger = dict(step.parameters)
        assert ledger["integral_unit"] == ("cm^-2" if cumulative else "cm^-2 s^-1")
        for key, expected in (("source_integral", 40), ("outside_si_table_integral", 10),
                              ("supported_integral", 30), ("mapped_integral", 30),
                              ("below_let_window_integral", 0), ("above_let_window_integral", 0)):
            assert float(ledger[key]) == pytest.approx(expected * scale)
        if s is products.hze_aggregate_let:
            assert step.name == "gcr_zero_al_hze_let_balance"
            assert ledger["ledger_scope"] == "represented_ions_only"
            assert ledger["charges"] == "2,26"
        else:
            assert step.name == "gcr_zero_al_point_to_si_let"
            assert ledger["energy_overlap_MeV_per_nucleon"] == "2..8"
    # Proton counts belong only to the mixed diagnostic curve.
    assert _let_counts(products.mixed_let_diagnostic) == pytest.approx(tuple(
        h+p for h, p in zip(_let_counts(products.hze_aggregate_let), _let_counts(products.proton_let), strict=True)
    ))


def test_zero_al_point_gcr_let_limited_output_window_marks_both_tails() -> None:
    products = _zero_al_analytic_let(AssessmentMode.PEAK, centers=(2.0, 2.5))
    # j_Fe(L)=j(L+1)+j(9-L)=10 on [1,4]. The geometric display bins
    # have edges 2/sqrt(1.25), sqrt(5), 2.5*sqrt(1.25).
    low, middle, high = 2/1.25**0.5, 5**0.5, 2.5*1.25**0.5
    for s, scale in ((products.hze_let_by_z[26], 1), (products.hze_aggregate_let, 3)):
        assert _let_counts(s) == pytest.approx((10*scale*(middle-low), 10*scale*(high-middle)))
        ledger = dict(s.transformation_chain[-1].parameters)
        assert float(ledger["below_let_window_integral"]) == pytest.approx(10*scale*(low-1))
        assert float(ledger["above_let_window_integral"]) == pytest.approx(10*scale*(4-high))
        assert float(ledger["mapped_integral"]) == pytest.approx(10*scale*(high-low))
        assert float(ledger["outside_si_table_integral"]) == pytest.approx(10*scale)
        assert s.completeness is SpectrumCompleteness.INCOMPLETE
        assert any("LET window excludes" in reason for reason in s.incomplete_reasons)


def test_zero_al_point_gcr_empty_energy_overlap_is_not_an_extrapolated_product() -> None:
    products = _zero_al_analytic_let(AssessmentMode.CUMULATIVE, energy=(9.0, 11.0), centers=None)
    for s, scale in ((products.hze_let_by_z[26], 1), (products.hze_aggregate_let, 3)):
        assert not any(_let_counts(s))
        assert s.completeness is SpectrumCompleteness.INCOMPLETE
        assert any("energy domain incomplete" in reason for reason in s.incomplete_reasons)
        ledger = dict(s.transformation_chain[-1].parameters)
        assert float(ledger["source_integral"]) == pytest.approx(20*scale)
        assert float(ledger["outside_si_table_integral"]) == pytest.approx(20*scale)
        for key in ("supported_integral", "mapped_integral", "below_let_window_integral", "above_let_window_integral"):
            assert float(ledger[key]) == 0.0
    single_ion_ledger = dict(products.hze_let_by_z[26].transformation_chain[-1].parameters)
    assert single_ion_ledger["energy_overlap_MeV_per_nucleon"] == "empty"


def test_zero_al_point_gcr_automatic_common_grid_covers_interior_si_maximum() -> None:
    # L=40 only at interior Si knot E=5. Neither the source endpoints nor
    # the proton LET curve reaches it. The exact Fe density is 10/13 on [1,40].
    products = _zero_al_analytic_let(AssessmentMode.PEAK, centers=None, peak_let=40.0)
    fe = products.hze_let_by_z[26]
    assert fe.bin_edges is not None
    assert fe.bin_edges[0] <= 1.0 and fe.bin_edges[-1] >= 40.0
    assert _let_counts(fe) == pytest.approx(tuple(
        (10/13)*max(0.0, min(b, 40.0)-max(a, 1.0))
        for a, b in zip(fe.bin_edges, fe.bin_edges[1:])
    ))
    ledger = dict(fe.transformation_chain[-1].parameters)
    assert float(ledger["mapped_integral"]) == pytest.approx(30.0)
    assert float(ledger["above_let_window_integral"]) == 0.0
