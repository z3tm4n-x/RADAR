"""Synthetic end-to-end source wiring; not a physical validation of SRIM/OST.

Only the source model and geomagnetic step are controlled here. Actual bounded
SRIM Al transport, Si electronic mapping, aggregates and output tables run.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest

from radar.core.products import SpectrumProduct
from radar.core.log import LogLevel
from radar.core.profiles import (
    OST_134_1044_2007_DOCUMENT, MethodologyProfile, SourceModelFamily, SourceModelMetadata,
)
from radar.core.project import (
    CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig, ShieldingConfig,
)
from radar.core.result import ComponentStatus
from radar.core.spectra import ParticleSpecies
from radar.core.types import (
    AssessmentMode, DoseQuantity, LetSpectrumRole, Particle, RadiationProductKind, RadiationSource,
    SpectrumAxisKind, SpectrumCompleteness,
)
from radar.core.units import Unit
from radar.gcr.model import GcrModelInput, GcrModelResult
from radar.output_tables import OutputTable, OutputTableKind, TableCell
from radar.pipelines.gcr import GcrPipelineResult, calculate_gcr_pipeline
from radar.pipelines.sep import SepPipelineResult, calculate_sep_pipeline
from radar.sep.model import SepModelInput, SepModelResult
from radar.shielding.hze_policy import SrimHzeTransportOptions
from radar.shielding.srim_dataset import SrimHzeDataset
from test_srim_hze_pipeline import LET_EDGES, _product, _table

SOURCES = (RadiationSource.GCR, RadiationSource.SEP)
DATASET_SHA = "a" * 64
SHIELDS = (.01, .1, 1., 3., 10.)


def _products(source: RadiationSource) -> tuple[SpectrumProduct, ...]:
    hze = tuple(_product(source=source, peak=peak) for peak in (False, True))
    if source is RadiationSource.GCR:
        return hze
    # SepModelResult always requires a proton mission fluence. The zero witness
    # leaves the HZE particle-balance test isolated; no peak proton is fabricated.
    proton = _product(
        source=source, particle=Particle.PROTON, species=ParticleSpecies("p", 1, 1),
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY, x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUENCE, y=(0., 0., 0.),
    )
    return (proton, *hze)


def _metadata(source: RadiationSource) -> SourceModelMetadata:
    return SourceModelMetadata(
        source=source, model_family=SourceModelFamily.OST_134_1044_2007,
        name=f"synthetic_{source.value}_fixture", document=OST_134_1044_2007_DOCUMENT,
    )


@dataclass(frozen=True)
class _GcrFixture:
    @property
    def metadata(self) -> SourceModelMetadata:
        return _metadata(RadiationSource.GCR)

    def calculate(self, model_input: GcrModelInput) -> GcrModelResult:
        products = _products(RadiationSource.GCR)
        return GcrModelResult(
            spectra=tuple(p.spectrum for p in products), products=products,
            lifetime_years=model_input.lifetime_years, model=self.metadata.name,
            document=self.metadata.document,
        )


@dataclass(frozen=True)
class _SepFixture:
    @property
    def metadata(self) -> SourceModelMetadata:
        return _metadata(RadiationSource.SEP)

    def calculate(self, model_input: SepModelInput) -> SepModelResult:
        products = _products(RadiationSource.SEP)
        return SepModelResult(
            spectrum=products[0].spectrum, products=products,
            lifetime_years=model_input.lifetime_years,
            exceedance_probability=model_input.exceedance_probability,
            model=self.metadata.name, document=self.metadata.document,
        )


def _config(
    mode: AssessmentMode, *, lifetime: int = 1,
    profile: MethodologyProfile = MethodologyProfile.OST_134_1044_2007,
    shields: tuple[float, ...] = SHIELDS,
) -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(launch_year=2026, lifetime_years=lifetime),
        orbit=OrbitConfig.circular(35786., 0.),
        shielding=ShieldingConfig(thicknesses_g_cm2=shields),
        methodology=MethodologyConfig(profile=profile), assessment_mode=mode,
        dose_quantity=(DoseQuantity.DOSE_RATE if mode is AssessmentMode.PEAK
                       else DoseQuantity.ACCUMULATED_DOSE),
        dose_unit=Unit.RAD_PER_SECOND if mode is AssessmentMode.PEAK else Unit.RAD,
    )


def _options(*, missing: bool = False) -> SrimHzeTransportOptions:
    return SrimHzeTransportOptions(
        dataset=SrimHzeDataset(DATASET_SHA, {} if missing else {26: _table()},
                               {"fixture": "synthetic-only"}),
        let_edges=LET_EDGES,
    )


def _run(
    source: RadiationSource, config: CalculationConfig, options: SrimHzeTransportOptions,
) -> GcrPipelineResult | SepPipelineResult:
    if source is RadiationSource.GCR:
        return calculate_gcr_pipeline(config, _GcrFixture(), srim_hze=options)
    return calculate_sep_pipeline(config, _SepFixture(), srim_hze=options)


@pytest.fixture
def isolated_orbit(monkeypatch: pytest.MonkeyPatch) -> None:
    def identity(*, products: tuple[SpectrumProduct, ...], config: CalculationConfig) -> SimpleNamespace:
        del config
        return SimpleNamespace(
            products=products, penetration=SimpleNamespace(model="synthetic_identity_orbit"),
            rigidity_grid=SimpleNamespace(values_gv=(1., 2.)),
        )

    def forbid_legacy(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        pytest.fail("Native selection must not load or execute legacy HZE/LET tables.")

    for source in SOURCES:
        monkeypatch.setattr(
            f"radar.pipelines.{source.value}.apply_ost_geomagnetic_penetration_to_{source.value}_products",
            identity,
        )
        monkeypatch.setattr(
            f"radar.{source.value}.pipeline_shielding.calculate_{source.value}_hze_shielding_spectrum",
            forbid_legacy,
        )
    monkeypatch.setattr("radar.shielding.resources.load_normative_hze_al_range_tables", forbid_legacy)
    monkeypatch.setattr("radar.shielding.resources.load_normative_hze_si_let_tables", forbid_legacy)


def _row(table: OutputTable) -> dict[str, TableCell]:
    assert len(table.rows) == 1
    return dict(zip((column.key for column in table.columns), table.rows[0].cells, strict=True))


def _check_native_tables(
    tables: tuple[OutputTable, ...], source: RadiationSource, mode: AssessmentMode,
) -> None:
    assert len({table.table_id for table in tables}) == len(tables)
    remaining = {t.table_id: t for t in tables if "_srim_al_" in t.table_id}
    kind = (RadiationProductKind.MISSION_FLUENCE if mode is AssessmentMode.CUMULATIVE
            else RadiationProductKind.MAXIMUM_FLUX if source is RadiationSource.GCR
            else RadiationProductKind.PEAK_FLUX)
    has_protons = source is RadiationSource.SEP and mode is AssessmentMode.CUMULATIVE
    for thickness in SHIELDS:
        prefix = f"{source.value}_srim_al_{thickness!r}_{mode.value}_"
        batch = {key.removeprefix(prefix): remaining.pop(key)
                 for key in tuple(remaining) if key.startswith(prefix)}
        ion = f"let_z26_{kind.value}"
        proton = f"{source.value}_proton_let_behind_al"
        roles = {"energy_0", "let_0", ion, proton, "support_ledger"}
        if has_protons:
            roles.add("energy_1")
        assert batch.keys() == roles
        for role, table in batch.items():
            metadata = dict(table.metadata)
            assert metadata["thickness_g_cm2"] == repr(thickness)
            assert metadata["assessment_mode"] == mode.value
            assert metadata["normative_export_allowed"] == "false"
            assert metadata["time_factor"] == "none"
            assert metadata["status"] == "INCOMPLETE"
            if role != "support_ledger":
                assert table.kind is OutputTableKind.SPECTRUM
                assert metadata["source"] == source.value

        assert dict(batch["energy_0"].metadata)["species_z"] == "26"
        aggregate = dict(batch["let_0"].metadata)
        species = dict(batch[ion].metadata)
        assert aggregate["let_role"] == LetSpectrumRole.HZE_DIRECT_ION.value
        assert aggregate["species_aggregate"] == "true"
        assert species["let_role"] == LetSpectrumRole.HZE_SPECIES.value
        assert species["species_z"] == "26" and species["assessment_aggregate"] == "false"
        # A one-ion aggregate must reproduce Fe once, not add the report-only copy.
        assert batch["let_0"].rows == batch[ion].rows

        diagnostic = dict(batch[proton].metadata)
        assert diagnostic["let_role"] == LetSpectrumRole.PROTON_DIAGNOSTIC.value
        assert diagnostic["diagnostic_only"] == "true"
        if has_protons:
            assert dict(batch["energy_1"].metadata)["particle"] == Particle.PROTON.value
            assert diagnostic["input_table_id"] == batch["energy_1"].table_id
            assert batch[proton].rows and float(diagnostic["covered_energy_integral"]) == 0.
        else:
            assert diagnostic["availability"] == "unavailable"
            assert not batch[proton].rows and "input_table_id" not in diagnostic

        ledger = batch["support_ledger"]
        assert ledger.kind is OutputTableKind.SUMMARY
        row = _row(ledger)
        assert row["source_integral"] == pytest.approx(140.)
        assert row["mapped_let_integral"] == pytest.approx(140.)
        assert row["outside_al_fraction"] == 0.
        assert row["status"] == "INCOMPLETE"
        column = next(c for c in ledger.columns if c.key == "source_integral")
        assert column.unit == ("cm^-2 s^-1" if mode is AssessmentMode.PEAK else "cm^-2")
    assert not remaining


@pytest.mark.usefixtures("isolated_orbit")
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("mode", tuple(AssessmentMode))
def test_native_source_path_uses_selected_mode_and_all_shields(
    source: RadiationSource, mode: AssessmentMode,
) -> None:
    result = _run(source, _config(mode), _options())
    assert len(result.source_products) == (2 if source is RadiationSource.GCR else 3)
    assert len(result.shielding_let_by_thickness) == len(SHIELDS)
    energy_count = 2 if source is RadiationSource.SEP and mode is AssessmentMode.CUMULATIVE else 1
    assert len(result.shielded_products) == energy_count * len(SHIELDS)
    assert len(result.let_products) == len(SHIELDS)
    for stage in result.shielding_let_by_thickness:
        native = stage.srim_hze_result
        assert native is not None and native.assessment_mode is mode
        assert len(native.cases) == 1 and not native.normative_export_allowed
        assert not stage.hze_by_kind and not stage.let_results_by_kind
        assert not stage.diagnostic_let_products
        for product in stage.products:
            assert product.spectrum.assessment_mode is mode
            assert product.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
        aggregate, = stage.let_products
        assert aggregate.spectrum.let_role is LetSpectrumRole.HZE_DIRECT_ION
        assert aggregate.spectrum.integral_conserved() == pytest.approx(140.)
    calc = result.calculation_result
    for suffix in ("pipeline", "shielding", "let"):
        assert calc.component_status(f"{source.value}_{suffix}") is ComponentStatus.INCOMPLETE
    with pytest.raises(ValueError):
        result.production_release_products()
    # Native tables must exist even when the GCR source fixture has no optional
    # calculate_source_spectra() method (old output builder returns empty then).
    _check_native_tables(calc.output_tables, source, mode)
    models = {model.name: model for model in calc.model_info}
    for name in (f"{source.value}_srim_hze", f"{source.value}_al_shielding", f"{source.value}_si_let"):
        assert models[name].status == "diagnostic"
        assert DATASET_SHA in models[name].source
        assert "RADAR shielding normative tables" not in models[name].source
    assert "proton direct-ionization LET excluded" in models[f"{source.value}_si_let"].source
    native_warning, = tuple(entry for entry in calc.log.entries
                            if "dataset_sha256" in dict(entry.details))
    assert native_warning.level is LogLevel.WARNING
    assert "Proton LET is report-only; mixed LET is not generated" in native_warning.message
    warning_details = dict(native_warning.details)
    assert warning_details["dataset_sha256"] == DATASET_SHA
    assert warning_details["normative_export_allowed"] == "false"
    assert warning_details["mixed_let_diagnostic"] == "not_generated_with_native_hze"
    assert warning_details["mixed_let_diagnostic_requested"] == str(
        calc.config.methodology.include_mixed_let_diagnostic).lower()


@pytest.mark.usefixtures("isolated_orbit")
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("mode", tuple(AssessmentMode))
def test_all_missing_native_pair_is_incomplete_not_zero_or_legacy_fallback(
    source: RadiationSource, mode: AssessmentMode,
) -> None:
    result = _run(source, _config(mode, shields=(1.,)), _options(missing=True))
    positive, = result.shielding_let_by_thickness
    assert not positive.let_products
    assert not any(p.spectrum.particle is Particle.HZE for p in positive.products)
    assert positive.srim_hze_result is not None
    assert positive.incomplete_reasons
    for suffix in ("pipeline", "shielding", "let"):
        assert result.calculation_result.component_status(
            f"{source.value}_{suffix}") is ComponentStatus.INCOMPLETE
    ledgers = tuple(t for t in result.calculation_result.output_tables
                    if t.table_id.endswith("support_ledger"))
    assert len(ledgers) == 1
    positive_row = _row(next(t for t in ledgers if dict(t.metadata)["thickness_g_cm2"] == "1.0"))
    assert positive_row["z"] == 26 and positive_row["status"] == "INCOMPLETE"
    assert positive_row["reasons"]
    assert positive_row["source_integral"] is None
    assert positive_row["represented_integral"] is None
    assert positive_row["mapped_let_integral"] is None
    with pytest.raises(ValueError):
        result.production_release_products()


@pytest.mark.usefixtures("isolated_orbit")
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("mode", tuple(AssessmentMode))
def test_no_extra_mission_time_factor_after_source_products(
    source: RadiationSource, mode: AssessmentMode,
) -> None:
    # The fixture already owns its peak/mission units and supplies identical
    # spectra for either SAS. Transport must neither multiply nor divide them.
    short = _run(source, _config(mode, lifetime=1, shields=(1.,)), _options())
    long = _run(source, _config(mode, lifetime=5, shields=(1.,)), _options())
    for a, b in zip(short.shielded_products + short.let_products,
                    long.shielded_products + long.let_products, strict=True):
        assert a.spectrum.x == b.spectrum.x
        assert a.spectrum.y == b.spectrum.y
        assert a.spectrum.y_unit is b.spectrum.y_unit
        assert a.spectrum.mission_duration_s == b.spectrum.mission_duration_s


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("profile", tuple(p for p in MethodologyProfile
                                         if p is not MethodologyProfile.OST_134_1044_2007))
def test_native_selection_rejects_every_non_ost_profile_before_loading(
    source: RadiationSource, profile: MethodologyProfile,
) -> None:
    with pytest.raises(ValueError, match="only in the OST profile"):
        _run(source, _config(AssessmentMode.CUMULATIVE, profile=profile), _options())


@pytest.mark.parametrize("source", SOURCES)
def test_native_selection_rejects_an_untyped_options_object(source: RadiationSource) -> None:
    with pytest.raises(ValueError, match="Explicit SrimHzeTransportOptions"):
        _run(source, _config(AssessmentMode.CUMULATIVE), cast(SrimHzeTransportOptions, object()))
