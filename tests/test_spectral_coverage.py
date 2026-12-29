import json
from dataclasses import replace

import pytest

from radar.core.project import (
    CalculationConfig,
    MethodologyConfig,
    MissionConfig,
    OrbitConfig,
    ShieldingConfig,
)
from radar.core.result import CalculationResult
from radar.core.types import AssessmentMode, DoseQuantity
from radar.core.units import Unit
from radar.output_tables import OutputTableColumn, OutputTableKind, output_table_from_rows
from radar.spectral_coverage import coverage_blocks_required_spectra, spectral_coverage_table
from radar.spectral_forms import spectral_forms
from radar.project_file import ProjectFile


def _result(*tables, mode="cumulative", shields=(0.1,), diagnostics=True):
    peak = mode == "peak"
    return CalculationResult(
        config=CalculationConfig(
            mission=MissionConfig(launch_year=2026, lifetime_years=5),
            orbit=OrbitConfig.circular(altitude_km=400, inclination_deg=51.6),
            shielding=ShieldingConfig(thicknesses_g_cm2=shields),
            methodology=MethodologyConfig(include_protons_in_let=diagnostics),
            assessment_mode=AssessmentMode(mode),
            dose_quantity=DoseQuantity.DOSE_RATE if peak else DoseQuantity.ACCUMULATED_DOSE,
            dose_unit=Unit.RAD_PER_SECOND if peak else Unit.RAD,
        ),
        output_tables=tables,
    )


_SIGNATURES = (
    (6, "sep", "proton", None),
    (7, "gcr", "proton", None),
    (8, "erb", "proton", None),
    (9, "sep+gcr+erb", "proton", None),
    (10, "erb", "electron", None),
    (11, "sep", "hze", "hze_direct_ion"),
    (12, "gcr", "hze", "hze_direct_ion"),
    (13, "sep", "proton", "proton_diagnostic"),
    (14, "gcr", "proton", "proton_diagnostic"),
    (15, "erb", "proton", "proton_diagnostic"),
    (16, "sep+gcr", "hze", "hze_direct_ion"),
)


def _spectrum(item=6, *, mode="cumulative", shield=0.1, empty=False, **override):
    _, src, particle, role = _SIGNATURES[item - 6]
    peak = mode == "peak"
    if role:
        x = Unit.LET
        y = Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE
    else:
        x = Unit.MEV
        y = Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE
    meta = dict(
        assessment_mode=mode,
        source=src,
        particle=particle,
        shielding_areal_density_g_cm2=format(shield, ".17g"),
        thickness_g_cm2=format(shield, ".12g"),
        shielding_material="aluminium",
        shield_material="Al",
        location="behind_shield",
        axis_kind="linear_energy_transfer" if role else "kinetic_energy",
        completeness="complete",
        species_aggregate=str(particle == "hze").lower(),
    )
    if "+" in src:
        meta["required_product"] = "all_hze_let" if role else "all_proton_energy"
        meta["temporal_semantics"] = (
            "sum_of_source_peak_envelopes" if peak else "mission_fluence_sum"
        )
        meta["input_products"] = json.dumps(
            [dict(source=s, model=f"{s}_source", datasets=[f"{s}_data"]) for s in src.split("+")]
        )
    else:
        quantity = "let_differential_fluence" if role else "differential_fluence"
        if peak:
            quantity = (
                "let_differential_flux"
                if role
                else ("peak_differential_flux" if src == "sep" else "maximum_differential_flux")
            )
        meta["quantity"] = quantity
        meta["temporal_basis"] = (
            ("sep_peak" if src == "sep" else "source_maximum") if peak else "mission_total"
        )
        meta["component"] = "primary_csda" if particle == "electron" else "total"
    if role:
        meta["let_role"] = role
    meta.update(override)
    return output_table_from_rows(
        table_id=f"fixture_{item}",
        title="Test",
        kind=OutputTableKind.SPECTRUM,
        columns=(
            OutputTableColumn("x", "x", x.value),
            OutputTableColumn("value", "value", y.value),
        ),
        rows=() if empty else ({"x": 1.0, "value": 0.0},),
        metadata=meta,
    )


@pytest.mark.parametrize("mode,first,scale", [("peak", 1, 1.), ("cumulative", 6, 1826.25)])
def test_five_engineering_views_do_not_forge_missing_or_daily_values(mode, first, scale):
    tables = []
    for item in (6, 7, 8, 11, 12):
        table = _spectrum(item, mode=mode, **({"radbelt_trace_support": "unavailable",
                                               "completeness": "incomplete"} if item == 8 else {}))
        if item != 8:
            table = replace(table, rows=(replace(table.rows[0], cells=(1.0, 3.75)),))
        tables.append(table)
    data = _result(*tables, mode=mode)
    saved = ProjectFile.create(data.config, calculation_result=data)
    report = spectral_forms(saved)
    assert report["purpose"] == "diagnostic_only"
    assert report["result_sha256"] == saved.result_sha256
    for i, form in enumerate(report["forms"]):
        assert form["form"] == f"П.{i + first}"
        assert form["project_item"] == (7, 12, 6, 11, 8)[i]
        assert len(form["columns"]) == 5
        missing, present = form["columns"][:2]
        assert missing["status"] == "not_requested" and missing["spectrum"] is None
        if i == 4:
            assert present["status"] == "incomplete" and present["spectrum"]["values"] == [None]
        else:
            assert present["spectrum"]["values"][0] * scale == pytest.approx(3.75)
            assert ("day^-1" in present["spectrum"]["unit"]) == (first == 6)


def _rows(table):
    return [dict(zip([c.key for c in table.columns], r.cells, strict=True)) for r in table.rows]


@pytest.mark.parametrize("mode", ["peak", "cumulative"])
def test_full_roster_is_not_normative_release(mode):
    data = _result(*(_spectrum(i, mode=mode) for i in range(6, 17)), mode=mode)
    table = spectral_coverage_table(data)
    rows = _rows(table)
    assert [r["item"] for r in rows] == list(range(6, 17))
    assert all(r["status"] == "available" for r in rows)
    assert not coverage_blocks_required_spectra(table)
    assert not data.is_release_ready()
    assert dict(table.metadata)["scope"] == "spectral_outputs_not_release_qualification"
    assert json.loads(rows[3]["evidence"])["inputs"][1] == {
        "source": "gcr",
        "model": "gcr_source",
        "datasets": ["gcr_data"],
    }


def test_missing_disabled_and_empty_diagnostics_separate_from_zero():
    empty = _spectrum(
        15,
        empty=True,
        completeness="incomplete",
        incomplete_reasons='["outside Si stopping table"]',
    )
    table = spectral_coverage_table(
        _result(_spectrum(10), empty, diagnostics=False, shields=(0.1, 1.0))
    )
    rows = _rows(table)
    assert len(rows) == 22
    assert [r["status"] for r in rows[7:10]] == ["not_requested", "not_requested", "unavailable"]
    assert rows[4]["status"] == "available"  # Actual zero in a complete nonempty spectrum.
    assert rows[9]["table_id"] == empty.table_id and "outside Si" in rows[9]["reason"]
    assert rows[9 + 11]["status"] == "missing"  # Deselecting mixed LET does not disable ERB.
    assert rows[4 + 11]["status"] == "missing"
    assert coverage_blocks_required_spectra(table)


@pytest.mark.parametrize(
    "wrong",
    [
        dict(assessment_mode="peak"),
        dict(location="on_orbit"),
        dict(shield_material="Si"),
        dict(thickness_g_cm2="0.11"),
        dict(component="secondary"),
        dict(source="gcr"),
    ],
)
def test_no_wrong_source_or_orbit_or_shield_or_component_substituted(wrong):
    assert _rows(spectral_coverage_table(_result(_spectrum(**wrong))))[0]["status"] == "missing"


def test_display_rounded_shield_not_used_as_physical_identity():
    shield = 0.123456789012345
    table = spectral_coverage_table(_result(_spectrum(shield=shield), shields=(shield,)))
    assert _rows(table)[0]["status"] == "available"
    other_shield = float(format(shield, ".12g"))
    assert (
        _rows(spectral_coverage_table(_result(_spectrum(shield=shield), shields=(other_shield,))))[
            0
        ]["status"]
        == "missing"
    )


@pytest.mark.parametrize(
    "wrong",
    [
        dict(let_role="hze_species"),
        dict(species_aggregate="false"),
        dict(let_role="mixed_proton_hze_diagnostic"),
        dict(particle="mixed_ion"),
    ],
)
def test_hze_only_signature_not_a_single_species_or_mixed(wrong):
    assert _rows(spectral_coverage_table(_result(_spectrum(12, **wrong))))[6]["status"] == "missing"


def test_duplicate_signature_blocks_roster_and_keeps_both_ids():
    orig = _spectrum()
    table = spectral_coverage_table(_result(orig, replace(orig, table_id="other")))
    row = _rows(table)[0]
    assert row["status"] == "ambiguous" and row["blocks_required"] is True
    assert row["table_id"] == "fixture_6, other"


def test_wrong_dimensions_or_inconsistent_completeness_do_not_pass():
    good = _spectrum()
    broken = replace(good, columns=(good.columns[0], OutputTableColumn("value", "y", "rad")))
    row = _rows(spectral_coverage_table(_result(broken)))[0]
    assert row["status"] == "incomplete" and "units" in row["reason"]
    row = _rows(
        spectral_coverage_table(_result(_spectrum(incomplete_reasons='["unexpected loss"]')))
    )[0]
    assert row["status"] == "incomplete" and row["reason"] == "unexpected loss"
    row = _rows(spectral_coverage_table(_result(_spectrum(temporal_basis="mean_internal"))))[0]
    assert row["status"] == "incomplete" and "temporal" in row["reason"]


def test_partial_or_absent_peak_envelope_not_mistaken_for_required_synchronous_peak():
    tables = [_spectrum(i, mode="peak") for i in range(6, 17) if i not in (9, 16)]
    tables.append(_spectrum(9, mode="peak", temporal_semantics="synchronous_maximum"))
    out = spectral_coverage_table(_result(*tables, mode="peak"))
    for row in (_rows(out)[3], _rows(out)[10]):
        assert row["role"] == "diagnostic_peak_envelope" and row["blocks_required"] is False
    assert _rows(out)[3]["status"] == "incomplete" and _rows(out)[10]["status"] == "missing"
    assert not coverage_blocks_required_spectra(out)
    assert coverage_blocks_required_spectra(spectral_coverage_table(_result(*tables)))


@pytest.mark.parametrize(
    "wrong,expected",
    [
        (dict(input_products='[{"source":"gcr"},{"source":"gcr"},{"source":"erb"}]'), "incomplete"),
        (dict(source="sep+gcr"), "missing"),
        (dict(location="on_orbit"), "missing"),
        (dict(particle="hze"), "missing"),
    ],
)
def test_aggregate_requires_typed_source_roster(wrong, expected):
    assert _rows(spectral_coverage_table(_result(_spectrum(9, **wrong))))[3]["status"] == expected


def test_native_path_uses_recorded_dataset_refs_not_the_legacy_workbook():
    model = "src+gcr_proton_al_shielding_primary_survival_secondary+survival"
    tmp = _spectrum(7, hze_backend="catima_bounded", model=model)
    native_p = replace(tmp, metadata=tuple((k, v) for k, v in tmp.metadata if k != "component"))
    native_hze = _spectrum(
        12,
        hze_backend="catima_bounded",
        model_dataset_refs='["CATIMA-specific"]',
        status="INCOMPLETE",
    )
    out = _rows(spectral_coverage_table(_result(native_p, native_hze)))
    assert out[1]["status"] == "available" and "hze_backend" not in out[1]["evidence"]
    assert out[6]["status"] == "incomplete"
    assert json.loads(out[6]["evidence"]) == {
        "hze_backend": "catima_bounded",
        "datasets": ["CATIMA-specific"],
    }
    assert out[8]["status"] == "missing" and "catima_bounded" in out[8]["reason"]


def test_wrong_coverage_table_rejected():
    with pytest.raises(ValueError):
        coverage_blocks_required_spectra(_spectrum())


def test_missing_or_duplicated_manifest_row_cannot_pass_even_if_individual_flags_are_false():
    full = spectral_coverage_table(_result(*(_spectrum(i) for i in range(6, 17))))
    assert coverage_blocks_required_spectra(replace(full, rows=full.rows[1:]))
    assert coverage_blocks_required_spectra(replace(full, rows=(*full.rows[1:], full.rows[-1])))
