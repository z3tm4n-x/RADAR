"""Portable checks of the runtime provider and its ordinary output contract."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from radar.core.types import AssessmentMode, RadiationSource
from radar.pipelines.hze_output import srim_shielding_output_tables
from radar.shielding.hze_policy import SrimHzeTransportOptions
from radar.shielding.let_combined import combine_hze_let_spectra
from radar.shielding.srim_dataset import SrimHzeDataset
from radar.shielding import resources
from test_srim_hze_dataset import bundle
from test_srim_hze_pipeline import LET_EDGES, _product, _table


def _options(*, missing: bool = False, **kwargs: Any) -> SrimHzeTransportOptions:
    dataset = SrimHzeDataset("0" * 64, MappingProxyType({} if missing else {26: _table()}),
                             MappingProxyType({}))
    return SrimHzeTransportOptions(dataset, **{"let_edges": LET_EDGES, **kwargs})


@pytest.mark.parametrize("peak", [False, True])
@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("thickness", [0., .01, 1., 10.])
def test_ordinary_tables_preserve_units_balance_and_explicit_edges(
    peak: bool, source: RadiationSource, thickness: float,
) -> None:
    product = _product(source=source, peak=peak, x=(.1, 1., 10., 100., 200.), y=(2.,) * 5)
    assert product.spectrum.assessment_mode is not None
    result = _options().calculate(products=(product,), thicknesses_g_cm2=(thickness,),
                                  assessment_mode=product.spectrum.assessment_mode)
    case = result.cases[0]
    assert case.energy_product is not None and case.let_product is not None
    tables = srim_shielding_output_tables(
        source=source, native_result=result, shielded_products=(case.energy_product,),
        let_products=(case.let_product,),
    )
    ledger = tables[-1]
    row = dict(zip((c.key for c in ledger.columns), ledger.rows[0].cells, strict=True))
    assert row["source_integral"] == pytest.approx(399.8)
    assert row["outside_al_domain_integral"] == pytest.approx(0. if thickness == 0 else 201.8)
    assert row["outside_al_fraction"] == pytest.approx(0. if thickness == 0 else 201.8 / 399.8)
    assert row["balance_residual"] == pytest.approx(0., abs=1e-10)
    assert row["let_balance_residual"] == pytest.approx(0., abs=1e-10)
    assert ledger.columns[2].unit == ("cm^-2 s^-1" if peak else "cm^-2")
    assert dict(ledger.metadata)["normative_export_allowed"] == "false"
    assert dict(ledger.metadata)["stopped_particle_classification_established"] == "false"
    assert all(dict(table.metadata)["time_factor"] == "none" for table in tables)


def test_missing_table_has_null_not_zero_numeric_output() -> None:
    result = _options(missing=True).calculate(
        products=(_product(),), thicknesses_g_cm2=(1.,), assessment_mode=AssessmentMode.CUMULATIVE)
    tables = srim_shielding_output_tables(source=RadiationSource.SEP, native_result=result,
                                         shielded_products=(), let_products=())
    assert len(tables) == 1
    row = dict(zip((c.key for c in tables[0].columns), tables[0].rows[0].cells, strict=True))
    assert row["source_integral"] is None and row["outside_al_fraction"] is None
    assert row["z"] == 26 and row["status"] == "INCOMPLETE"
    assert "unavailable" in str(row["reasons"])


def test_common_explicit_let_bins_are_summed_without_reconstruction() -> None:
    result = _options().calculate(products=(_product(),), thicknesses_g_cm2=(1.,),
                                  assessment_mode=AssessmentMode.CUMULATIVE)
    case = result.cases[0]
    assert case.let_product is not None
    left = case.let_product.spectrum
    right = replace(left, y=tuple(2 * y for y in left.y))
    combined = combine_hze_let_spectra(hze_let_spectra=(left, right))
    assert combined.bin_edges == LET_EDGES
    assert combined.y == tuple(3 * y for y in left.y)
    assert combined.integral_conserved() == pytest.approx(3 * left.integral_conserved())
    assert combined.species is not None and combined.species.is_aggregate


@pytest.mark.parametrize("edges", [(0., 1.), (0., 1., 1.), (0., float("nan"), 2.),
                                   (0., True, 2.), (-1., 1., 2.), [0., 1., 2.]])
def test_options_reject_bad_grids_before_calculation(edges: Any) -> None:
    with pytest.raises(ValueError):
        _options(let_edges=edges)


def test_options_load_authenticated_bundle(tmp_path: Path) -> None:
    path, sha = bundle(tmp_path)
    options = SrimHzeTransportOptions.from_bundle(path, expected_sha256=sha)
    assert options.dataset.sha256 == sha and tuple(options.dataset.tables_by_z) == (2,)
    assert not options.normative_export_allowed
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        SrimHzeTransportOptions.from_bundle(path, expected_sha256="0" * 64)


def test_loader_does_not_read_legacy_hze_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden() -> Any:
        pytest.fail("Legacy HZE loader must not run for explicit SRIM selection")
    monkeypatch.setattr(resources, "load_normative_hze_al_range_tables", forbidden)
    monkeypatch.setattr(resources, "load_normative_hze_si_let_tables", forbidden)
    tables = resources.load_normative_shielding_tables(include_hze=False)
    assert tables.hze_al_ranges_by_z == {} and tables.hze_si_let_by_z == {}
    assert tables.proton_al_range is not None and tables.proton_si_let is not None


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_loader_rejects_nonboolean_switch(value: Any) -> None:
    with pytest.raises(ValueError, match="boolean"):
        resources.load_normative_shielding_tables(include_hze=value)


def test_runtime_inventory_cannot_be_changed_by_mutating_callers_mapping() -> None:
    tables = {26: _table()}
    options = SrimHzeTransportOptions(SrimHzeDataset("0" * 64, tables, {}))
    tables.clear()
    assert tuple(options.dataset.tables_by_z) == (26,)
    with pytest.raises(TypeError):
        options.dataset.tables_by_z[2] = _table()  # type: ignore[index]


def test_wrong_inventory_key_is_rejected_before_source_calculation() -> None:
    with pytest.raises(ValueError, match="identities"):
        SrimHzeTransportOptions(SrimHzeDataset("0" * 64, {2: _table()}, {}))
