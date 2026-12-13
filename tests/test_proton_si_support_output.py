from dataclasses import replace

import pytest

import radar.proton_si_support_output as output
from radar.core.products import SpectrumProduct
from radar.core.spectra import ShieldingDescriptor, Spectrum1D
from radar.core.types import (
    AssessmentMode, Particle, RadiationProductKind, RadiationSource, SpectrumCompleteness,
    SpectrumLocation, SpectrumOrdinateBasis, SpectrumQuantity,
)
from radar.core.units import Unit
from radar.output_tables import output_table_from_snapshot, output_table_snapshot


def _product() -> SpectrumProduct:
    return SpectrumProduct(RadiationProductKind.MISSION_FLUENCE, Spectrum1D(
        x=(900., 1300., 11000.), y=(2., 1., 0.5), bin_edges=(800., 1000., 2000., 12000.),
        x_unit=Unit.MEV, y_unit=Unit.DIFFERENTIAL_FLUENCE, source=RadiationSource.GCR,
        particle=Particle.PROTON, quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
        assessment_mode=AssessmentMode.CUMULATIVE, location=SpectrumLocation.BEHIND_SHIELD,
        shielding=ShieldingDescriptor("Al", 0.1), completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("transport not qualified",),
        model="gcr_proton_al_shielding_primary_survival_secondary",
    ))


def _rows(*products):
    table = output.proton_si_dose_support_table(
        thicknesses_g_cm2=(0.1, 0.0), products_by_thickness={0.1: products},
    )
    saved = output_table_snapshot(table)
    assert output_table_from_snapshot(saved) == table
    assert len(table.rows) == 12
    assert dict(table.metadata)["included_in_total"] == "false"
    assert dict(table.metadata)["normative_export_allowed"] == "false"
    return {(r["source"], r["thickness_g_cm2"], r["table"]): r for r in saved["rows"]}


def test_comparison_partitions_fluence_without_summing_the_two_doses():
    rows = _rows(_product())
    cat, ref = (rows["gcr", 0.1, t] for t in ("catima", "pstar_1_2"))
    assert cat["status"] == "covered" and ref["status"] == "partial"
    assert cat["upstream_completeness"] == ref["upstream_completeness"] == "incomplete"
    assert (cat["positive_min_mev"], cat["positive_max_mev"]) == (800., 12000.)
    assert cat["fluence_total_cm2"] == ref["fluence_total_cm2"] == 6400.
    assert cat["fluence_above_cm2"] == 0. and ref["fluence_above_cm2"] == 1000.
    assert ref["uncovered_fluence_percent"] == pytest.approx(100 * 1000 / 6400)
    assert cat["covered_dose_rad"] > cat["common_window_dose_rad"] > 0
    assert ref["covered_dose_rad"] == ref["common_window_dose_rad"] > 0
    assert (cat["common_min_mev"], ref["common_max_mev"]) == (0.09, 10000.)
    for key in (("sep", 0.1, "catima"), ("gcr", 0.0, "pstar_1_2")):
        assert rows[key]["status"] == "unavailable" and rows[key]["fluence_total_cm2"] is None


def test_absent_or_ambiguous_proton_product_is_not_physical_zero():
    p = _product()
    for inputs in ((p, p), (replace(p, spectrum=replace(p.spectrum, shielding=ShieldingDescriptor("Si", 0.1))),),
                   (replace(p, spectrum=replace(p.spectrum, shielding=ShieldingDescriptor("Al", 0.2))),)):
        row = _rows(*inputs)["gcr", 0.1, "catima"]
        assert row["status"] == "unavailable" and row["reason"] and row["covered_dose_rad"] is None
    row = _rows(replace(p, spectrum=replace(p.spectrum, y=(0., 0., 0.))))["gcr", 0.1, "catima"]
    assert row["status"] == "zero_represented_fluence" and row["covered_dose_rad"] == 0.
    assert row["uncovered_fluence_percent"] is None


def test_missing_reference_does_not_remove_catima_diagnostic_or_fake_a_common_window(monkeypatch):
    def missing():
        raise FileNotFoundError("missing reference")

    monkeypatch.setattr(output, "load_pstar_silicon", missing)
    rows = _rows(_product())
    cat, ref = (rows["gcr", 0.1, t] for t in ("catima", "pstar_1_2"))
    assert cat["status"] == "covered" and cat["common_window_dose_rad"] is None
    assert ref["status"] == "unavailable" and ref["reason"] == "missing reference"
    assert ref["covered_dose_rad"] is None
