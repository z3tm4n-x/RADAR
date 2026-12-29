"""Independent provider wiring and finite-domain accounting, without native data."""
from __future__ import annotations

from dataclasses import replace
from math import nextafter
from types import MappingProxyType
from typing import Any

import pytest

from radar.core.spectra import let_integral_above
from radar.core.types import AssessmentMode, RadiationSource, SpectrumCompleteness
from radar.pipelines.catima_hze import calculate_catima_hze_products
from radar.pipelines.hze_output import hze_shielding_output_tables
from radar.shielding.catima_dataset import CatimaHzeDataset
from radar.shielding.hze_policy import CatimaHzeTransportOptions, resolve_hze_transport
from test_catima_hze_transport import table
from hze_fixtures import _product

EDGES = (0., 1., 3., 10.)


@pytest.mark.parametrize("cut", [True, float("nan"), float("inf"), -0.5, 10., nextafter(1., 2.)])
def test_invalid_or_unrepresentable_let_cut_is_rejected(cut):
    with pytest.raises(ValueError):
        options().with_let_thresholds((cut,))


def test_exact_threshold_at_plateau_and_no_partial_bin_tail():
    # This synthetic ion has L(E) = 2 over its entire energy range.
    initial = options()
    refined = initial.with_let_thresholds((2.5, 2., 2., 1.))
    assert initial.let_edges == EDGES
    assert refined.let_edges == (0., 1., 2., 2.5, 3., 10.)
    result = refined.calculate(products=(_product(),), thicknesses_g_cm2=(0.,),
                               assessment_mode=AssessmentMode.CUMULATIVE)
    s = result.cases[0].let_product.spectrum
    assert let_integral_above(s.bin_edges, s.y, 2.) == pytest.approx(140.)
    assert let_integral_above(s.bin_edges, s.y, 2.5) == 0.
    with pytest.raises(ValueError, match="--let-threshold"):
        let_integral_above(s.bin_edges, s.y, 2.25)
    with pytest.raises(ValueError, match="ЛПЭ"):
        s.integral_over_bins(2.25, 10.)
    assert s.integral_over_bins(2., 10.) == pytest.approx(140.)


def options(*, missing: bool = False, **kwargs: Any) -> CatimaHzeTransportOptions:
    dataset = CatimaHzeDataset("a" * 64, MappingProxyType({} if missing else {26: table(jump=True)}),
                               MappingProxyType({}))
    return CatimaHzeTransportOptions(dataset, **{"let_edges": EDGES, **kwargs})


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("peak", [False, True])
@pytest.mark.parametrize("shield", [0., .01, .1, 1., 3., 10.])
def test_native_products_retain_all_source_units_and_explicit_provider(
    source: RadiationSource, peak: bool, shield: float,
) -> None:
    product = _product(source=source, peak=peak)
    mode = AssessmentMode.PEAK if peak else AssessmentMode.CUMULATIVE
    result = options().calculate(products=(product,), thicknesses_g_cm2=(shield,), assessment_mode=mode)
    case = result.cases[0]
    assert case.transport is not None and case.let_result is not None
    assert case.energy_product is not None and case.let_product is not None
    assert case.transport.ledger.source_integral == pytest.approx(140.)
    expected = 140. if shield < 10. else 139.98
    assert case.transport.ledger.supported_exit_integral == pytest.approx(expected)
    assert case.let_result.ledger.mapped_integral == pytest.approx(expected)
    assert result.completeness is SpectrumCompleteness.INCOMPLETE
    assert not result.normative_export_allowed
    for downstream in result.products:
        assert downstream.spectrum.assessment_mode is mode
        assert downstream.spectrum.mission_duration_s == product.spectrum.mission_duration_s
        assert downstream.spectrum.temporal_basis is product.spectrum.temporal_basis
        assert "catima" in downstream.spectrum.model
    exported = hze_shielding_output_tables(
        source=source, native_result=result, shielded_products=(case.energy_product,),
        let_products=(case.let_product,), backend_id="catima_bounded",
    )
    assert all("catima" in item.table_id for item in exported)
    assert all(dict(item.metadata)["hze_backend"] == "catima_bounded" for item in exported)
    assert exported[-1].columns[2].unit == ("cm^-2 s^-1" if peak else "cm^-2")


def test_full_incident_domain_includes_tail_without_a_srim_join() -> None:
    product = _product(x=(.01, 5000., 50000., 100000.), y=(1.,)*4)
    result = options().calculate(products=(product,), thicknesses_g_cm2=(10.,),
                                 assessment_mode=AssessmentMode.CUMULATIVE)
    case = result.cases[0]
    assert case.transport is not None
    ledger = case.transport.ledger
    assert ledger.outside_al_domain_integral == 0.
    assert ledger.source_integral == pytest.approx(99999.99)
    assert ledger.unresolved_low_residual_integral == pytest.approx(10.)
    assert ledger.supported_exit_integral == pytest.approx(99989.99)
    assert dict(case.transport.spectrum.transformation_chain[-1].parameters)["srim_splice"] == "none"


def test_missing_pair_stays_missing_at_positive_shield_and_identity_at_zero() -> None:
    result = options(missing=True).calculate(products=(_product(),), thicknesses_g_cm2=(0., 1.),
                                              assessment_mode=AssessmentMode.CUMULATIVE)
    assert result.cases[0].energy_product is not None
    assert result.cases[0].let_product is None
    assert result.cases[1].energy_product is None
    assert all("CATIMA HZE table pair is unavailable" in case.incomplete_reasons[0]
               for case in result.cases)


def test_sources_and_modes_remain_separate() -> None:
    products = tuple(_product(source=source, peak=peak)
                     for source in (RadiationSource.GCR, RadiationSource.SEP) for peak in (False, True))
    result = options().calculate(products=products, thicknesses_g_cm2=(1.,), assessment_mode=AssessmentMode.PEAK)
    assert len(result.cases) == 2
    assert {case.source for case in result.cases} == {RadiationSource.GCR, RadiationSource.SEP}


def test_mass_trace_must_match_without_rounding() -> None:
    with pytest.raises(ValueError, match="mass mismatch"):
        options().calculate(products=(_product(trace=("56",)),), thicknesses_g_cm2=(1.,),
                            assessment_mode=AssessmentMode.CUMULATIVE)


def test_duplicate_product_is_not_counted_twice() -> None:
    product = _product()
    with pytest.raises(ValueError, match="Duplicate upstream"):
        options().calculate(products=(product, product), thicknesses_g_cm2=(1.,),
                            assessment_mode=AssessmentMode.CUMULATIVE)


@pytest.mark.parametrize("changes", [{"thicknesses_g_cm2": ()}, {"thicknesses_g_cm2": (1., 1.)},
                                      {"thicknesses_g_cm2": (float("nan"),)}, {"let_edges": (0., 1., 1.)}])
def test_bad_request_rejected_even_when_inventory_empty(changes: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = dict(products=(_product(),), tables={}, thicknesses_g_cm2=(1.,),
                                  assessment_mode=AssessmentMode.CUMULATIVE, let_edges=EDGES)
    with pytest.raises(ValueError):
        calculate_catima_hze_products(**{**kwargs, **changes})


def test_inventory_snapshot_and_explicit_selection_contract() -> None:
    supplied = {26: table()}
    selected = CatimaHzeTransportOptions(CatimaHzeDataset("a"*64, supplied, {}))
    supplied.clear()
    assert tuple(selected.dataset.tables_by_z) == (26,)
    assert resolve_hze_transport(hze_transport=selected) is selected
    assert resolve_hze_transport() is None
    with pytest.raises(ValueError, match="CATIMA"):
        resolve_hze_transport(hze_transport=object())


def test_let_output_cannot_be_labelled_as_other_backend() -> None:
    result = options().calculate(products=(_product(),), thicknesses_g_cm2=(1.,),
                                 assessment_mode=AssessmentMode.CUMULATIVE)
    with pytest.raises(ValueError, match="backend must agree"):
        hze_shielding_output_tables(source=RadiationSource.SEP, native_result=result,
                                    shielded_products=(), let_products=(), backend_id="srim_observed_bounded")


def test_output_grid_changes_do_not_reconstruct_source_density() -> None:
    product = _product(x=(1., 20., 100.), y=(1., 50., 2.))
    coarse = options(output_energy_edges=(.01, 50., 100000.))
    fine = replace(coarse, output_energy_edges=(.01, 1., 2., 5., 10., 50., 100., 100000.))
    results = [selected.calculate(products=(product,), thicknesses_g_cm2=(1.,),
                                   assessment_mode=AssessmentMode.CUMULATIVE) for selected in (coarse, fine)]
    lets = [result.cases[0].let_product for result in results]
    assert lets[0] is not None and lets[1] is not None
    assert lets[0].spectrum.y == lets[1].spectrum.y
