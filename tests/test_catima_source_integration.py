"""Actual bounded CATIMA operators in synthetic GCR/SEP runtime source chains.

Analytic stopping witnesses test wiring and accounting, not physical accuracy.
"""
from __future__ import annotations

from dataclasses import replace
import json
from unittest.mock import Mock

import pytest

from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig
from radar.core.result import ComponentStatus
from radar.core.spectra import ParticleSpecies
from radar.core.types import AssessmentMode, Particle, RadiationSource, SpectrumCompleteness
from radar.output_tables import OutputTableKind
from radar.pipelines.gcr import GcrPipelineResult, calculate_gcr_pipeline
from radar.pipelines.sep import SepPipelineResult, calculate_sep_pipeline
from radar.shielding.catima_dataset import CatimaHzeDataset
from radar.shielding.hze_policy import CatimaHzeTransportOptions
from test_catima_hze_transport import table
from test_gcr_pipeline_shielding import _tables
from test_srim_hze_pipeline import _product
from test_srim_shielding_integration import _api, _forbid_legacy
from test_srim_source_pipeline_integration import (
    DATASET_SHA, SOURCES, _GcrFixture, _SepFixture, _config, _row,
    isolated_orbit as isolated_orbit,
)

SHIELDS = (.01, .1, 1., 3., 10.)


def _options(*, missing: bool = False) -> CatimaHzeTransportOptions:
    return CatimaHzeTransportOptions(
        CatimaHzeDataset(DATASET_SHA, {} if missing else {26: table()},
                         {"fixture": "synthetic-only"}),
        let_edges=(0., 1., 3., 5.),
    )


def _run(
    source: RadiationSource, config: CalculationConfig, options: CatimaHzeTransportOptions,
) -> GcrPipelineResult | SepPipelineResult:
    if source is RadiationSource.GCR:
        return calculate_gcr_pipeline(config, _GcrFixture(), hze_transport=options)
    return calculate_sep_pipeline(config, _SepFixture(), hze_transport=options)


@pytest.mark.usefixtures("isolated_orbit")
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("mode", tuple(AssessmentMode))
@pytest.mark.parametrize("profile", (
    MethodologyProfile.OST_134_1044_2007,
    MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
    MethodologyProfile.OST_WITH_IRENE_ERB,
))
def test_catima_runtime_all_shields_modes_and_provider_identity(
    source: RadiationSource, mode: AssessmentMode, profile: MethodologyProfile,
) -> None:
    result = _run(source, _config(mode, shields=SHIELDS, profile=profile), _options())
    assert len(result.shielding_let_by_thickness) == len(SHIELDS)
    energy_count = 2 if source is RadiationSource.SEP and mode is AssessmentMode.CUMULATIVE else 1
    assert len(result.shielded_products) == energy_count * len(SHIELDS)
    assert len(result.let_products) == len(SHIELDS)
    for stage in result.shielding_let_by_thickness:
        native = stage.hze_transport_result
        assert native is not None and native.assessment_mode is mode
        assert stage.srim_hze_result is None
        assert len(native.cases) == 1 and not native.normative_export_allowed
        assert not stage.hze_by_kind and not stage.let_results_by_kind
        assert not stage.diagnostic_let_products
        case, = native.cases
        assert case.transport is not None
        expected = 140. - max(0., 2 * (case.thickness_g_cm2 + .01 - 10.))
        assert case.transport.ledger.supported_exit_integral == pytest.approx(expected)
        assert stage.let_products[0].spectrum.integral_conserved() == pytest.approx(expected)
        for product in stage.products:
            assert product.spectrum.assessment_mode is mode
            assert product.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
    calc = result.calculation_result
    for suffix in ("pipeline", "shielding", "let"):
        assert calc.component_status(f"{source.value}_{suffix}") is ComponentStatus.INCOMPLETE
    with pytest.raises(ValueError):
        result.production_release_products()
    native_tables = {t.table_id: t for t in calc.output_tables if "_catima_al_" in t.table_id}
    assert len({t.table_id for t in calc.output_tables}) == len(calc.output_tables)
    assert not any("_srim_al_" in t.table_id for t in calc.output_tables)
    source_kind = ("mission_fluence" if mode is AssessmentMode.CUMULATIVE else
                   "peak_flux" if source is RadiationSource.SEP else "maximum_flux")
    expected_ids: set[str] = set()
    for thickness in SHIELDS:
        prefix = f"{source.value}_catima_al_{thickness!r}_{mode.value}_"
        spectra = {*(f"energy_{i}" for i in range(energy_count)), "let_0",
                   f"let_z26_{source_kind}", f"{source.value}_proton_let_behind_al"}
        expected_ids.update(prefix + suffix for suffix in (*spectra, "support_ledger"))
        for suffix in spectra:
            assert native_tables[prefix + suffix].kind is OutputTableKind.SPECTRUM
        assert native_tables[prefix + "support_ledger"].kind is OutputTableKind.SUMMARY
        assert dict(native_tables[prefix + "energy_0"].metadata)["particle"] == "hze"
        aggregate = native_tables[prefix + "let_0"]
        individual = native_tables[prefix + f"let_z26_{source_kind}"]
        assert dict(aggregate.metadata)["let_role"] == "hze_direct_ion"
        assert dict(individual.metadata)["let_role"] == "hze_species"
        assert dict(individual.metadata)["assessment_aggregate"] == "false"
        assert aggregate.rows == individual.rows  # the only HZE in this fixture is Fe

        # A separate diagnostic table exists even when no proton input exists.
        # Only the cumulative SEP fixture supplies a (deliberately zero) proton spectrum.
        proton = native_tables[prefix + f"{source.value}_proton_let_behind_al"]
        pm = dict(proton.metadata)
        assert pm["let_role"] == "proton_diagnostic" and pm["diagnostic_only"] == "true"
        assert pm["input_component"] == f"{source.value}_proton_total_energy_behind_al"
        if source is RadiationSource.SEP and mode is AssessmentMode.CUMULATIVE:
            assert pm["input_table_id"] == prefix + "energy_1"
            assert dict(native_tables[pm["input_table_id"]].metadata)["particle"] == "proton"
            assert proton.rows and all(row.cells[1] == 0. for row in proton.rows)
        else:
            assert not proton.rows and pm["availability"] == "unavailable"
            assert "input_table_id" not in pm
            assert json.loads(pm["incomplete_reasons"]) == [
                f"expected one selected shielded TOTAL {source.value} proton input; found 0"
            ]
    assert set(native_tables) == expected_ids
    for output in native_tables.values():
        metadata = dict(output.metadata)
        assert metadata["hze_backend"] == "catima_bounded"
        assert metadata["assessment_mode"] == mode.value
        assert metadata["normative_export_allowed"] == "false"
        assert metadata["time_factor"] == "none"
        if output.kind is OutputTableKind.SUMMARY:
            row = _row(output)
            expected = 140. - max(0., 2 * (float(metadata["thickness_g_cm2"]) + .01 - 10.))
            assert row["z"] == 26 and row["kind"] == source_kind
            assert row["source_integral"] == pytest.approx(140.)
            assert row["supported_exit_integral"] == pytest.approx(expected)
            assert row["unresolved_low_residual_integral"] == pytest.approx(140. - expected)
            assert row["mapped_let_integral"] == pytest.approx(expected)
            assert row["outside_al_fraction"] == 0.
            assert row["status"] == "INCOMPLETE"
            column = next(c for c in output.columns if c.key == "source_integral")
            assert column.unit == ("cm^-2 s^-1" if mode is AssessmentMode.PEAK else "cm^-2")
    models = {model.name: model for model in calc.model_info}
    assert f"{source.value}_srim_hze" not in models
    for name in (f"{source.value}_catima_hze", f"{source.value}_al_shielding", f"{source.value}_si_let"):
        assert models[name].status == "diagnostic"
        assert "CATIMA" in models[name].source and DATASET_SHA in models[name].source
        assert "SRIM" not in models[name].source
    native_warning, = tuple(entry for entry in calc.log.entries
                            if "hze_backend" in dict(entry.details))
    assert dict(native_warning.details)["hze_backend"] == "catima_bounded"
    assert "CATIMA" in native_warning.message


@pytest.mark.usefixtures("isolated_orbit")
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("mode", tuple(AssessmentMode))
def test_catima_missing_ion_stays_missing_not_zero_or_legacy_fallback(
    source: RadiationSource, mode: AssessmentMode,
) -> None:
    result = _run(source, _config(mode, shields=(1.,)), _options(missing=True))
    stage, = result.shielding_let_by_thickness
    assert stage.hze_transport_result is not None and stage.srim_hze_result is None
    assert not stage.let_products
    assert not any(p.spectrum.particle is Particle.HZE for p in stage.products)
    assert stage.incomplete_reasons
    for suffix in ("pipeline", "shielding", "let"):
        assert result.calculation_result.component_status(
            f"{source.value}_{suffix}") is ComponentStatus.INCOMPLETE
    ledger, = tuple(t for t in result.calculation_result.output_tables
                    if t.table_id.endswith("support_ledger"))
    row = _row(ledger)
    assert row["status"] == "INCOMPLETE" and row["reasons"]
    assert row["source_integral"] is None and row["mapped_let_integral"] is None
    with pytest.raises(ValueError):
        result.production_release_products()


@pytest.mark.usefixtures("isolated_orbit")
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("mode", tuple(AssessmentMode))
def test_catima_source_contract_gets_no_additional_mission_time_factor(
    source: RadiationSource, mode: AssessmentMode,
) -> None:
    short = _run(source, _config(mode, lifetime=1, shields=(1.,)), _options())
    long = _run(source, _config(mode, lifetime=5, shields=(1.,)), _options())
    for a, b in zip(short.shielded_products + short.let_products,
                    long.shielded_products + long.let_products, strict=True):
        assert a.spectrum.x == b.spectrum.x and a.spectrum.y == b.spectrum.y
        assert a.spectrum.y_unit is b.spectrum.y_unit
        assert a.spectrum.mission_duration_s == b.spectrum.mission_duration_s


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("profile", tuple(p for p in MethodologyProfile if p not in (
    MethodologyProfile.OST_134_1044_2007, MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
    MethodologyProfile.OST_WITH_IRENE_ERB,
)))
def test_catima_explicit_transport_rejects_unsupported_profile(
    source: RadiationSource, profile: MethodologyProfile,
) -> None:
    with pytest.raises(ValueError, match="only in the OST profile"):
        _run(source, _config(AssessmentMode.CUMULATIVE, profile=profile), _options())


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("peak", [False, True])
def test_catima_zero_shield_is_separate_lower_stage_check_with_single_provider_call(
    monkeypatch: pytest.MonkeyPatch, source: RadiationSource, peak: bool,
) -> None:
    # Project shielding inputs retain their original strictly-positive contract.
    # Zero shield is an explicit transport identity check, not a config change.
    module, single, _ = _api(source)
    _forbid_legacy(monkeypatch, module, source)
    options = _options()
    calculate = Mock(wraps=options.calculate)
    monkeypatch.setattr(CatimaHzeTransportOptions, "calculate", calculate)
    product = _product(source=source, peak=peak)
    result = single(products=(product,), tables=_tables(), thickness_g_cm2=0.,
                    hze_transport=options)
    calculate.assert_called_once_with(products=(product,), thicknesses_g_cm2=(0.,),
                                      assessment_mode=product.spectrum.assessment_mode)
    assert result.srim_hze_result is None and result.hze_transport_result is not None
    case, = result.hze_transport_result.cases
    assert case.transport is not None and case.let_result is not None
    assert case.transport.ledger.source_integral == pytest.approx(140.)
    assert case.transport.ledger.supported_exit_integral == pytest.approx(140.)
    assert result.let_products[0].spectrum.integral_conserved() == pytest.approx(140.)


@pytest.mark.parametrize("source", SOURCES)
def test_catima_partial_aggregate_keeps_missing_ion_reason(source: RadiationSource) -> None:
    _, single, _ = _api(source)
    iron = _product(source=source)
    missing = replace(iron, spectrum=replace(iron.spectrum, species=ParticleSpecies("Ni", 28, 58)))
    result = single(products=(iron, missing), tables=_tables(), thickness_g_cm2=1.,
                    hze_transport=_options())
    assert result.srim_hze_result is None and result.hze_transport_result is not None
    assert len(result.hze_transport_result.cases) == 2
    assert len(result.let_products) == 1
    aggregate = result.let_products[0].spectrum
    assert aggregate.bin_edges == _options().let_edges
    assert aggregate.integral_conserved() == pytest.approx(140.)
    assert any("unavailable for Z=28" in reason for reason in aggregate.incomplete_reasons)
