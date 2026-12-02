from pathlib import Path

import pytest

from radar.__main__ import main
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig
from radar.core.result import CalculationResult
from radar.core.types import AssessmentMode, DoseQuantity
from radar.core.units import Unit
from radar.output_tables import (
    OutputTable, OutputTableColumn, OutputTableKind, TableCell, output_table_from_rows,
)
from radar.project_io import save_project_file
from radar.proton_si_support_output import SUPPORT_TABLE_ID


def _config(mode: AssessmentMode) -> CalculationConfig:
    peak = mode is AssessmentMode.PEAK
    return CalculationConfig(
        mission=MissionConfig(launch_year=2026, lifetime_years=5),
        orbit=OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0),
        assessment_mode=mode,
        dose_quantity=DoseQuantity.DOSE_RATE if peak else DoseQuantity.ACCUMULATED_DOSE,
        dose_unit=Unit.RAD_PER_SECOND if peak else Unit.RAD,
    )


def _sample_table() -> OutputTable:
    row: dict[str, TableCell] = {
        "status": "partial", "reason": None, "table": "pstar_1_2", "source": "gcr",
        "thickness_g_cm2": 0.1, "fluence_above_cm2": 19, "fluence_below_cm2": 1,
        "uncovered_fluence_percent": 20.0, "covered_dose_rad": 12.5,
        "common_window_dose_rad": 8.0, "common_min_mev": 0.001, "common_max_mev": 1000,
        "table_min_mev": 0.001, "table_max_mev": 10000, "upstream_completeness": "incomplete",
    }
    return output_table_from_rows(
        table_id=SUPPORT_TABLE_ID, title="Проверка", kind=OutputTableKind.SUMMARY,
        columns=[OutputTableColumn(key=key, title=key) for key in row],
        rows=[
            row,
            {**row, "source": "erb", "status": "zero_represented_fluence",
             "fluence_above_cm2": 0.0, "fluence_below_cm2": 0.0, "covered_dose_rad": 0.0,
             "uncovered_fluence_percent": None, "common_window_dose_rad": 0.0},
            {**row, "source": "sep", "status": "unavailable", "reason": "missing product",
             "covered_dose_rad": None, "fluence_above_cm2": None, "fluence_below_cm2": None,
             "uncovered_fluence_percent": None, "common_window_dose_rad": None},
        ],
    )


def test_support_view_reports_saved_fluence_fraction_and_partial_dose_separately(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "saved.json"
    config = _config(AssessmentMode.CUMULATIVE)
    result = CalculationResult(config=config).set_output_table(_sample_table())
    save_project_file(path, config, calculation_result=result)
    original = path.read_bytes()
    assert main(["show", str(path), "--proton-dose-support"]) == 0
    text = capsys.readouterr().out
    assert "Al 0.1 г/см² | ГКЛ | pstar_1_2 | partial" in text
    assert "Статус входного спектра: incomplete" in text
    assert "диапазон: 0.001–10000 МэВ" in text
    assert "флюенс ниже диапазона: 1 см⁻²; флюенс выше диапазона: 19 см⁻²" in text
    assert "вне диапазона: 20 % флюенса; доза на покрытой части: 12.5 рад(Si)" in text
    assert "Доза в общем диапазоне 0.001–1000 МэВ: 8 рад(Si)" in text
    assert "ЕРПЗ | pstar_1_2 | zero_represented_fluence" in text
    assert "вне диапазона: н/д; доза на покрытой части: 0 рад(Si)" in text
    assert "СКЛ | pstar_1_2 | unavailable" in text and "Причина: missing product" in text
    assert "флюенс выше диапазона: н/д; вне диапазона: н/д; доза на покрытой части: н/д" in text
    assert path.read_bytes() == original


@pytest.mark.parametrize("with_result", (True, False))
@pytest.mark.parametrize("mode", (AssessmentMode.CUMULATIVE, AssessmentMode.PEAK))
def test_support_view_handles_absent_and_inapplicable_tables_without_imputing_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: AssessmentMode, with_result: bool,
) -> None:
    path = tmp_path / "old.json"
    config = _config(mode)
    result = CalculationResult(config=config) if with_result else None
    save_project_file(path, config, calculation_result=result)
    assert main(["show", str(path), "--proton-dose-support"]) == 0
    text = capsys.readouterr().out
    if mode is AssessmentMode.PEAK:
        assert "Пиковый режим" in text and "нет сохранённой" not in text
    else:
        assert "нет сохранённой таблицы" in text and "новый расчёт" in text
    assert "0" not in text


def test_support_view_is_mutually_exclusive_with_spectral_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["show", str(tmp_path / "unread.json"), "--spectral-coverage", "--proton-dose-support"])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--proton-dose-support" in error and "--spectral-coverage" in error
