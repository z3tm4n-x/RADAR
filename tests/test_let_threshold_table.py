import json
from dataclasses import replace

import pytest

from radar.compact_spectra import let_threshold_tsv
from radar.core.log import LogLevel
from radar.output_tables import OutputTableColumn, OutputTableKind, output_table_from_rows
from radar.project_file import ProjectFile
from radar.project_transport import ProjectHzeSelection
from test_spectral_coverage import _result, _spectrum


_EDGES = (0., 1.53, 30., 1000.)


def _project(mode="peak", depths=(.1,), items=(11, 12, 13, 16), edges=_EDGES, loss=None, **override):
    tables = []
    values = {11: (1e30, 2., 0.), 12: (0., 0., 1.), 13: (0., 1e5, 0.), 16: (1e30, 2., 1.)}
    for depth in depths:
        for item in items:
            meta = dict(hze_backend="catima_bounded", let_target="Si",
                        angular_basis="omnidirectional_4pi", ordinate_basis="bin_average",
                        bin_edges=json.dumps(edges), completeness="incomplete")
            if item == 11:
                meta.update(override)
            table = _spectrum(item, mode=mode, shield=depth, **meta)
            rows = tuple(replace(table.rows[0], cells=(x, y))
                         for x, y in zip((.1, 2., 31.), values[item], strict=True))
            prefix = f"fixture_{item}_{depth}"
            tables.append(replace(table, table_id=f"{prefix}_let_0", rows=rows))
            if item in (11, 12):
                record = dict(input_case="transported", outside_al_domain_integral=0,
                              below_output_window_integral=0, above_output_window_integral=0,
                              outside_si_domain_integral=0, below_let_window_integral=0,
                              above_let_window_integral=0)
                if item == 12 and loss:
                    record.update(loss)
                tables.append(output_table_from_rows(
                    table_id=f"{prefix}_support_ledger", title="CATIMA", kind=OutputTableKind.SUMMARY,
                    columns=tuple(OutputTableColumn(k, k) for k in record), rows=(record,),
                ))
    result = _result(*tables, mode=mode, shields=depths)
    selection = ProjectHzeSelection("catima_bounded", "a" * 64, edges)
    result = result.add_log_entry(LogLevel.INFO, "start", "settings",
                                  {"hze_selection": json.dumps(selection.snapshot())})
    return ProjectFile.create(result.config, calculation_result=result, hze_transport=selection)


@pytest.mark.parametrize("mode", ["peak", "cumulative"])
def test_thresholds_integrate_only_whole_hze_bins_for_each_shield(mode):
    lines = let_threshold_tsv(_project(mode, depths=(.1, 7.)), (1.53, 30.)).splitlines()
    assert "сут" not in lines[0]
    if mode == "peak":
        assert "см⁻²·с⁻¹" in lines[0] and "Сумма максимумов" in lines[0]
    else:
        assert "Флюенс за САС, см⁻²" in lines[0] and "с⁻¹" not in lines[0]
    assert lines[2:] == [
        "0,1\t1,53\t56,94\t970\t1026,94\tINCOMPLETE",
        "0,1\t30\t0\t970\t970\tINCOMPLETE",
        "7\t1,53\t56,94\t970\t1026,94\tINCOMPLETE",
        "7\t30\t0\t970\t970\tINCOMPLETE",
    ]


@pytest.mark.parametrize("threshold", [1.54, 1000.])
def test_threshold_must_start_an_actual_bin(threshold):
    with pytest.raises(ValueError, match="--let-threshold.*--output"):
        let_threshold_tsv(_project(), (threshold,))


@pytest.mark.parametrize("change", [
    dict(items=(11, 16)), dict(edges=(0., 1.53, 30., 100.)), dict(shield_geometry="slab"),
    dict(temporal_basis="mission_total"), dict(let_role="proton_diagnostic"),
    dict(loss=dict(input_case="missing_pair")), dict(loss=dict(above_let_window_integral=1)),
])
def test_incompatible_or_missing_inputs_do_not_become_zero(change):
    project = _project(**change)
    with pytest.raises(ValueError):
        let_threshold_tsv(project, (1.53,))
