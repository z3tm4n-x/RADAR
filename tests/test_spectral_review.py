"""Engineering output checks never grant a release or rewrite an old receipt."""

from dataclasses import replace
import json

import pytest

from radar.__main__ import main
from radar.output_tables import OutputTableColumn, OutputTableKind, output_table_from_rows
from radar.project_file import ProjectFile
from radar.spectral_coverage import spectral_coverage_table
from radar.spectral_review import review_spectra
from test_spectral_coverage import _result, _spectrum


def _table(item=6, **kwargs):
    meta = dict(angular_basis="omnidirectional_4pi", ordinate_basis="bin_average",
                bin_edges="[0.5, 1.5]", completeness="incomplete",
                incomplete_reasons='["method not approved"]')
    return _spectrum(item, **{**meta, **kwargs})


def _saved(*tables, mode="cumulative", diagnostics=True):
    result = _result(*tables, mode=mode, diagnostics=diagnostics)
    result = result.set_output_table(spectral_coverage_table(result))
    return ProjectFile.create(result.config, calculation_result=result)


def _review(*tables, **options):
    return {r.item: r for r in review_spectra(_saved(*tables, **options))}


def _chain(**params):
    fields = dict(csda_input="10", csda_in_window="0", csda_stopped="10", csda_outside_table="0",
                  csda_below_range_floor="0", csda_below_window="0", csda_above_window="0",
                  mt3_unknown_csda_upper="0")
    return json.dumps([{"name": "transfer", "parameters": {**fields, **params}}])


@pytest.mark.parametrize("mode", ["peak", "cumulative"])
def test_method_warning_is_not_missing_numerical_data(mode):
    rows = _review(_table(mode=mode, transformation_chain=_chain()), mode=mode)
    row = rows[6]
    assert (row.check, row.coverage, row.zero) == ("checked", "covered", True)
    assert row.status == "incomplete" and "not approved" in row.reason
    assert not row.release_allowed
    assert rows[7].check == "missing" and rows[7].zero is None


@pytest.mark.parametrize("meta", [
    {"angular_basis": "per_sr"}, {"temporal_basis": "source_maximum"},
    {"bin_edges": "[1,2]"}, {"ordinate_basis": "point_sample"},
    {"transformation_chain": _chain(csda_input="100")},
    {"transformation_chain": _chain(mt3_unknown_csda_upper="-1")},
    {"shield_geometry": "plane"},
])
def test_bad_metadata_or_balance_is_not_a_method_warning(meta):
    data = _review(_table(**meta))[6]
    assert data.check == "invalid" and not data.release_allowed


def test_unknown_missing_not_requested_and_ambiguous():
    assert _review(_table())[6].coverage == "unknown"
    assert _review(_table(15, empty=True))[15].check == "unavailable"
    assert _review(_table(), diagnostics=False)[13].check == "not_requested"
    assert _review(_table(), replace(_table(), table_id="copy"))[6].check == "ambiguous"


def test_partial_map_does_not_hide_balance_error_and_wrong_si_target():
    rows = _review(_table(8, radbelt_map_support="limited", transformation_chain=_chain(csda_input="100")),
                   _table(10, axis_kind="linear_energy_transfer"), _table(12, let_target="Al"))
    assert rows[8].check == rows[10].check == rows[12].check == "invalid"
    assert "баланс" in rows[8].detail


def test_sampling_note_survives_aggregation_and_partial_input():
    rows = _review(_table(6), _table(7), _table(8, transformation_chain=_chain(), irene_flux_samples="3",
                   irene_total_samples="4", irene_window="representative_turns"), _table(9),
                   _table(15, omitted_energy_integral="0"))
    for i in (8, 9, 15):
        assert rows[i].coverage == "partial"
        assert rows[i].detail.count("выборка витков") == 1


@pytest.mark.parametrize(("support", "level"), [
    ({"radbelt_trace_support": "unavailable"}, "unavailable"),
    ({"radbelt_map_support": "limited"}, "partial"),
    ({"radbelt_trace_support": "partial_contribution"}, "partial"),
    ({"irene_window": "full_mission", "irene_flux_samples": "4", "irene_total_samples": "5"}, "partial"),
    ({"irene_window": "representative_turns", "irene_flux_samples": "5", "irene_total_samples": "5"}, "covered"),
])
def test_proton_diagnostic_inherits_input_support(support, level):
    rows = _review(_table(8, transformation_chain=_chain(), **support),
                   _table(15, omitted_energy_integral="0"))
    for i in (8, 15):
        assert rows[i].coverage == level and rows[i].zero is True
        assert rows[i].check == "checked" and not rows[i].release_allowed


def test_aggregate_cannot_hide_missing_support():
    rows = _review(_table(6), _table(7), _table(8, radbelt_trace_support="unavailable"), _table(9))
    assert rows[9].check == "checked" and rows[9].coverage == "partial"
    assert "№8" in rows[9].detail


def test_model_zero_not_a_missing_table_and_active_ion_cannot_disappear():
    keys = ("outside_al_domain_integral", "below_output_window_integral",
            "above_output_window_integral", "outside_si_domain_integral",
            "below_let_window_integral", "above_let_window_integral", "unresolved_low_residual_integral")
    table = replace(_table(12), table_id="gcr_let_0")
    inputs = [dict(z=z, input_case="model_zero" if z in (84, 85, 86, 87, 88, 89, 91)
                   else "transported", source_integral=0, **dict.fromkeys(keys, 0)) for z in range(2, 93)]

    def check(rows):
        ledger = output_table_from_rows(
            table_id="gcr_support_ledger", title="Si", kind=OutputTableKind.SUMMARY,
            columns=tuple(OutputTableColumn(k, k) for k in ("z", "input_case", "source_integral", *keys)),
            rows=rows,
        )
        return _review(table, ledger)[12]

    assert check(inputs).coverage == "covered"
    assert "7" in check(inputs).detail
    assert check(inputs[1:]).coverage == "partial"
    assert check([*inputs[:-2], dict(inputs[-2], source_integral=1), inputs[-1]]).check == "invalid"
    assert check([dict(inputs[0], unresolved_low_residual_integral=-1), *inputs[1:]]).check == "invalid"
    inputs[0]["input_case"] = "missing_pair"
    assert check(inputs).coverage == "partial"
    inputs[0]["input_case"] = "model_zero"
    assert check(inputs).coverage == "unknown"


def test_project_coverage_tsv_is_a_read_only_view(tmp_path, capsys):
    p, dest = tmp_path / "source.json", tmp_path / "report.tsv"
    p.write_text(_saved(_table(10, radbelt_map_support="limited")).to_json(), encoding="utf-8")
    initial = p.read_bytes()
    args = ["show", str(p), "--spectral-coverage"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "все численные каналы нулевые" in out and "покрытие: частичное" in out
    assert "Нормативный выпуск: не разрешён" in out
    assert main([*args, "--tsv", str(dest)]) == 0
    saved = dest.read_bytes()
    lines = saved.decode("utf-8-sig").splitlines()
    assert len(lines) == 12
    assert "частичное" in lines[5] and "INCOMPLETE" in lines[5]
    assert main([*args, "--tsv", str(dest)]) != 0
    assert p.read_bytes() == initial and dest.read_bytes() == saved
