"""Selected native stopping replaces, rather than supplements, legacy HZE transport."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Any

import pytest

from radar.core.products import SpectrumProduct
from radar.core.spectra import ParticleSpecies
from radar.core.types import (
    LetSpectrumRole, Particle, RadiationSource, SpectrumAxisKind, SpectrumCompleteness,
)
from radar.core.units import Unit
import radar.gcr.pipeline_shielding as gcr
import radar.sep.pipeline_shielding as sep
from radar.shielding.hze_policy import SrimHzeTransportOptions
from radar.shielding.srim_dataset import POLICIES, SCHEMA, SrimHzeDataset
from test_gcr_pipeline_shielding import _tables
from test_srim_hze_pipeline import LET_EDGES, _product, _table


def _options(*, missing: bool = False) -> SrimHzeTransportOptions:
    dataset = SrimHzeDataset(
        "0" * 64, MappingProxyType({} if missing else {26: _table()}),
        MappingProxyType({"schema_version": SCHEMA, **POLICIES}),
    )
    return SrimHzeTransportOptions(dataset=dataset, let_edges=LET_EDGES)


def _api(source: RadiationSource) -> tuple[Any, Any, Any]:
    if source is RadiationSource.GCR:
        return gcr, gcr.calculate_gcr_shielding_let_products_for_thickness, gcr.calculate_gcr_shielding_let_products
    return sep, sep.calculate_sep_shielding_let_products_for_thickness, sep.calculate_sep_shielding_let_products


def _forbid_legacy(monkeypatch: pytest.MonkeyPatch, module: Any, source: RadiationSource) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Selected native transport must never call legacy HZE transport/LET")
    for suffix in ("hze_shielding_spectrum", "let_products"):
        monkeypatch.setattr(module, f"calculate_{source.value}_{suffix}", forbidden)


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("peak", [False, True])
def test_native_replaces_legacy_hze_in_both_modes(
    monkeypatch: pytest.MonkeyPatch, source: RadiationSource, peak: bool,
) -> None:
    module, _, batch = _api(source)
    _forbid_legacy(monkeypatch, module, source)
    upstream = _product(source=source, peak=peak)
    # Even though legacy tables contain Fe, they must not be used.
    results = batch(products=(upstream,), tables=_tables(),
                    thicknesses_g_cm2=(0., .01, .1, 1., 3., 10.), srim_hze=_options())
    for result in results:
        native = result.srim_hze_result
        assert native is not None and len(native.cases) == 1
        assert result.hze_by_kind == {} and result.let_results_by_kind == {}
        assert result.diagnostic_let_products == ()
        assert len(result.shielded_products) == len(result.let_products) == 1
        case = native.cases[0]
        assert case.energy_product == result.shielded_products[0]
        assert case.transport is not None and case.let_result is not None
        aggregate = result.let_products[0].spectrum
        assert aggregate.let_role is LetSpectrumRole.HZE_DIRECT_ION
        assert aggregate.species is not None and aggregate.species.is_aggregate
        assert aggregate.bin_edges == LET_EDGES
        assert aggregate.integral_conserved() == pytest.approx(case.let_result.ledger.mapped_integral)
        assert case.transport.ledger.source_integral == pytest.approx(140.)
        for product in result.products:
            assert product.spectrum.assessment_mode is upstream.spectrum.assessment_mode
            assert product.spectrum.mission_duration_s == upstream.spectrum.mission_duration_s
            assert product.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
        assert result.incomplete_reasons


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("thickness", [0., 1.])
def test_all_missing_native_ions_remain_explicit_without_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch, source: RadiationSource, thickness: float,
) -> None:
    module, single, _ = _api(source)
    _forbid_legacy(monkeypatch, module, source)
    result = single(products=(_product(source=source),), tables=_tables(),
                    thickness_g_cm2=thickness, srim_hze=_options(missing=True))
    assert result.srim_hze_result is not None
    assert result.let_products == ()
    assert len(result.shielded_products) == (1 if thickness == 0 else 0)
    assert any("unavailable for Z=26" in reason for reason in result.incomplete_reasons)
    case = result.srim_hze_result.cases[0]
    assert case.transport is None and not case.normative_export_allowed


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
def test_partial_aggregate_retains_missing_ion_reason(source: RadiationSource) -> None:
    _, single, _ = _api(source)
    iron = _product(source=source)
    missing = replace(iron, spectrum=replace(iron.spectrum, species=ParticleSpecies("Ni", 28, 58)))
    result = single(products=(iron, missing), tables=_tables(), thickness_g_cm2=1., srim_hze=_options())
    assert result.srim_hze_result is not None and len(result.srim_hze_result.cases) == 2
    assert len(result.let_products) == 1
    assert any("unavailable for Z=28" in reason
               for reason in result.let_products[0].spectrum.incomplete_reasons)
    assert result.let_products[0].spectrum.integral_conserved() == pytest.approx(140.)


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("peak", [False, True])
def test_native_aggregate_sums_ions_without_time_or_bin_edge_change(
    source: RadiationSource, peak: bool,
) -> None:
    _, single, _ = _api(source)
    iron = _product(source=source, peak=peak)
    nickel = _product(source=source, peak=peak, trace=("58",),
                      species=ParticleSpecies("Ni", 28, 58), y=(3., 3., 3.))
    options = _options()
    options = replace(options, dataset=replace(options.dataset, tables_by_z=MappingProxyType({
        26: _table(), 28: _table(mass="58", z=28),
    })))
    result = single(products=(iron, nickel), tables=_tables(), thickness_g_cm2=1., srim_hze=options)
    assert len(result.shielded_products) == 2 and len(result.let_products) == 1
    aggregate = result.let_products[0].spectrum
    assert aggregate.bin_edges == LET_EDGES
    assert aggregate.integral_conserved() == pytest.approx(350.)
    assert aggregate.y == pytest.approx((0., 350000., 0.))
    assert aggregate.mission_duration_s == iron.spectrum.mission_duration_s


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
def test_native_domain_accounting_survives_pipeline_integration(source: RadiationSource) -> None:
    _, single, _ = _api(source)
    upstream = _product(source=source, x=(.1, 1., 10., 100., 200.), y=(2.,) * 5)
    result = single(products=(upstream,), tables=_tables(), thickness_g_cm2=1., srim_hze=_options())
    native = result.srim_hze_result
    assert native is not None and native.cases[0].transport is not None
    ledger = native.cases[0].transport.ledger
    assert ledger.source_integral == pytest.approx(399.8)
    assert ledger.outside_al_domain_integral == pytest.approx(201.8)
    assert ledger.unresolved_low_residual_integral == pytest.approx(4. / 55.8)
    assert ledger.supported_exit_integral == pytest.approx(198. - 4. / 55.8)
    assert not ledger.stopped_particle_classification_established
    assert result.let_products[0].spectrum.integral_conserved() == pytest.approx(ledger.supported_exit_integral)


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
def test_native_route_rejects_mixed_modes_before_calculation(source: RadiationSource) -> None:
    _, single, _ = _api(source)
    with pytest.raises(ValueError, match="exactly one assessment mode"):
        single(products=(_product(source=source), _product(source=source, peak=True)),
               tables=_tables(), thickness_g_cm2=1., srim_hze=_options())


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
def test_native_route_rejects_wrong_radiation_source(source: RadiationSource) -> None:
    _, single, _ = _api(source)
    wrong = RadiationSource.SEP if source is RadiationSource.GCR else RadiationSource.GCR
    with pytest.raises(ValueError, match="products only"):
        single(products=(_product(source=wrong),), tables=_tables(), thickness_g_cm2=1., srim_hze=_options())


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("peak", [False, True])
def test_proton_transport_unchanged_with_native_hze(
    monkeypatch: pytest.MonkeyPatch, source: RadiationSource, peak: bool,
) -> None:
    module, single, _ = _api(source)
    _forbid_legacy(monkeypatch, module, source)
    iron = _product(source=source, peak=peak)
    proton = SpectrumProduct(iron.kind, replace(
        iron.spectrum, particle=Particle.PROTON, species=ParticleSpecies("p", 1, 1),
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY, x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
    ))
    values = dict(tables=_tables(), thickness_g_cm2=1.,
                  include_nonelastic_survival=False, include_secondary_protons=False)
    baseline = single(products=(proton,), **values)
    result = single(products=(iron, proton), srim_hze=_options(), **values)
    assert result.proton_by_kind == baseline.proton_by_kind
    protected_protons = tuple(product for product in result.shielded_products
                              if product.spectrum.particle is Particle.PROTON)
    assert protected_protons == baseline.shielded_products
    assert len(result.let_products) == 1  # HZE aggregate only, never proton LET substitution.
