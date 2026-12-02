"""Experimental GOST GCR source through the ordinary zero-Al Si LET operator."""

from dataclasses import replace
from math import fsum

import pytest

from radar.core.profiles import GOST_GCR_DOCUMENT, MethodologyProfile, SourceModelFamily
from radar.core.spectra import Spectrum1D
from radar.core.types import (
    AngularBasis, AssessmentMode, RadiationProductKind, RadiationSource,
    SpectrumCompleteness, SpectrumQuantity, TemporalBasis,
)
from radar.core.units import Unit
from radar.gcr.model import GcrModelInput, GostGcrModel
from radar.gcr.penetration import apply_ost_geomagnetic_penetration_to_gcr_products
from radar.gcr.pipeline_shielding import calculate_gcr_shielding_let_products_for_thickness
from radar.gcr.source_spectra import GOST_GCR_SOURCE_VERSION
from radar.shielding.resources import load_normative_shielding_tables
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS, build_stage4_reference_config


def _clipped_linear_integral(spectrum: Spectrum1D, low: float, high: float) -> float:
    # Midpoint quadrature is exact on each original affine segment, including
    # the final partial segment where the Si table ends between source nodes.
    areas = []
    for a, b, ja, jb in zip(spectrum.x, spectrum.x[1:], spectrum.y, spectrum.y[1:]):
        lo, hi = max(a, low), min(b, high)
        if lo < hi:
            mid = (lo + hi) / 2
            areas.append((hi - lo) * (ja + (jb - ja) * ((mid - a) / (b - a))))
    return fsum(areas)


@pytest.mark.parametrize("mode", (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE))
def test_gost_geo_zero_al_gcr_let_preserves_supported_ion_count(mode: AssessmentMode) -> None:
    geo = next(s for s in STAGE4_REFERENCE_SCENARIOS if s.name == "GEO")
    cfg = build_stage4_reference_config(geo, mode)
    cfg = replace(cfg, methodology=replace(cfg.methodology, profile=MethodologyProfile.OST_WITH_GOST_GCR))
    solar = build_calculation_solar_activity(cfg)
    model = GostGcrModel(
        energy_grid_mev_per_nucleon=(1., 10., 50., 200., 700., 1_000., 8_000., 20_000.),
        symbols=("H", "He", "Fe"), solar_activity=solar,
    )
    assert model.metadata.model_family is SourceModelFamily.GOST_GCR
    source = model.calculate(GcrModelInput(cfg.mission, solar))
    orbital = apply_ost_geomagnetic_penetration_to_gcr_products(config=cfg, products=source.products)
    peak = mode is AssessmentMode.PEAK
    kind = RadiationProductKind.MAXIMUM_FLUX if peak else RadiationProductKind.MISSION_FLUENCE
    differential = SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if peak else SpectrumQuantity.DIFFERENTIAL_FLUENCE
    selected = tuple(p for p in orbital.products if p.kind is kind and p.spectrum.quantity is differential)
    before = {p.spectrum.species.atomic_number: p.spectrum for p in selected if p.spectrum.species}
    assert set(before) == {1, 2, 26}
    tables = load_normative_shielding_tables()
    stage = calculate_gcr_shielding_let_products_for_thickness(
        products=selected, tables=tables, thickness_g_cm2=0.,
        include_secondary_protons=False, include_nonelastic_survival=False,
        include_mixed_let_diagnostic=False,
    )
    result = stage.let_results_by_kind[kind]
    assert set(result.hze_let_by_z) == {2, 26}
    targets = []
    for z, out in result.hze_let_by_z.items():
        src = before[z]
        assert src.y_unit == (Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY if peak
                              else Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY)
        assert src.model_reference is not None and out.model_reference is not None
        assert out.model_reference.name.startswith(src.model_reference.name + "+")
        assert out.model_reference.document_refs == src.model_reference.document_refs
        assert set(src.model_reference.dataset_refs) <= set(out.model_reference.dataset_refs)
        axis = tables.hze_si_let_by_z[z].energy_mev_per_nucleon
        assert src.x[0] >= axis[0] and src.x[0] < axis[-1] < src.x[-1] and axis[-1] not in src.x
        wanted = _clipped_linear_integral(src, axis[0], axis[-1])
        assert wanted > 0
        # Already omnidirectional; peak is a rate and cumulative is already a
        # fluence. The measure must match directly, without 4π or mission time.
        assert out.integral_conserved() == pytest.approx(wanted, rel=1e-12, abs=0)
        assert out.transformation_chain[-1].name == "gcr_zero_al_point_to_si_let"
        targets.append(wanted)
    assert result.hze_aggregate_let.integral_conserved() == pytest.approx(fsum(targets), rel=1e-12, abs=0)
    for out in (*result.hze_let_by_z.values(), result.hze_aggregate_let):
        assert out.model_reference is not None
        assert out.model_reference.version == GOST_GCR_SOURCE_VERSION
        assert GOST_GCR_DOCUMENT in out.model_reference.document_refs
        assert out.source is RadiationSource.GCR
        assert out.angular_basis is AngularBasis.OMNIDIRECTIONAL_4PI
        assert out.assessment_mode is mode
        assert out.temporal_basis is (TemporalBasis.SOURCE_MAXIMUM if peak else TemporalBasis.MISSION_TOTAL)
        assert out.x_unit is Unit.LET
        assert out.y_unit is (Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE)
        assert out.completeness is SpectrumCompleteness.INCOMPLETE
