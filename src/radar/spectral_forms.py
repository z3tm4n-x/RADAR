"""Engineering views of the five spectral channels, one mission mode per file."""

from __future__ import annotations

import json
from math import isclose, isfinite

from radar.compact_spectra import limited_support
from radar.core.display_units import accumulated_values_to_average_daily_values, days_for_mission_years
from radar.core.types import AssessmentMode
from radar.core.units import Unit
from radar.output_tables import OutputTable, TableCell
from radar.project_file import ProjectFile
from radar.spectral_coverage import spectral_coverage_table

# The project items are not form numbers. Never substitute #9 or a proton LET diagnostic.
_FORM_ITEMS = (7, 12, 6, 11, 8)
_FORM_DEPTHS = (0.01, 0.1, 0.5, 1.0, 3.0)


def _number(value: TableCell) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError("Недопустимое числовое значение спектра.")
    return float(value)


def _series(table: OutputTable, *, daily: bool, days: float, is_let: bool) -> dict[str, object]:
    meta = dict(table.metadata)
    x_unit = Unit.LET if is_let else Unit.MEV
    if daily:
        input_unit = Unit.DIFFERENTIAL_LET_FLUENCE if is_let else Unit.DIFFERENTIAL_FLUENCE
        unit = Unit.DIFFERENTIAL_LET_FLUENCE_PER_DAY if is_let else Unit.DIFFERENTIAL_FLUENCE_PER_DAY
    else:
        input_unit = unit = Unit.DIFFERENTIAL_LET_FLUX if is_let else Unit.DIFFERENTIAL_FLUX
    if [(c.key, c.unit) for c in table.columns] != [("x", x_unit), ("value", input_unit)]:
        raise ValueError(f"{table.table_id}: несовместимые единицы формы.")
    x = tuple(_number(row.cells[0]) for row in table.rows)
    y = tuple(_number(row.cells[1]) for row in table.rows)
    values = accumulated_values_to_average_daily_values(y, days) if daily else y
    if daily and any(not isclose(v * days, f, rel_tol=1e-12) for f, v in zip(y, values, strict=True)):
        raise ValueError("Невозможно восстановить исходный флюенс из среднесуточного значения.")
    unknown_zero = limited_support(meta)
    return {
        "x": x, "x_unit": x_unit.value, "unit": unit.value,
        "values": [None if unknown_zero and v == 0 else v for v in values],
        "zero_unconfirmed": unknown_zero,
        "bin_edges": json.loads(meta["bin_edges"]) if "bin_edges" in meta else None,
        "ordinate_basis": meta.get("ordinate_basis"), "angular_basis": meta.get("angular_basis"),
        "temporal_basis": meta.get("temporal_basis"), "model": meta.get("model"),
    }


def spectral_forms(project: ProjectFile) -> dict[str, object]:
    """Preserve native axes for each material layer; no invented common grid."""
    result = project.calculation_result
    if result is None:
        raise ValueError("Для форм нужен актуальный расчёт. Архив пересчитайте в отдельный файл.")
    daily = result.config.assessment_mode is AssessmentMode.CUMULATIVE
    days = days_for_mission_years(result.config.mission.lifetime_years)
    tables = {t.table_id: t for t in result.output_tables}
    coverage = spectral_coverage_table(result)
    keys = [c.key for c in coverage.columns]
    by_cell = {}
    for row in coverage.rows:
        fields = dict(zip(keys, row.cells, strict=True))
        by_cell[fields["item"], fields["thickness_g_cm2"]] = fields

    forms: list[dict[str, object]] = []
    for number, item in enumerate(_FORM_ITEMS, start=6 if daily else 1):
        columns: list[dict[str, object]] = []
        for depth in _FORM_DEPTHS:
            entry = by_cell.get((item, depth))
            column: dict[str, object] = {"al_g_cm2": depth, "spectrum": None}
            if entry is None:
                column.update(status="not_requested", reason="Толщина не задана в проекте")
            else:
                column.update({k: entry[k] for k in ("status", "reason", "table_id", "evidence")})
                if entry["status"] in ("available", "incomplete"):
                    table = tables[str(entry["table_id"])]
                    column["spectrum"] = _series(table, daily=daily, days=days, is_let=item in (11, 12))
            columns.append(column)
        forms.append({"form": f"П.{number}", "project_item": item, "columns": columns})
    return {
        "schema": "radar.engineering_views.v1", "purpose": "diagnostic_only",
        "program_version": project.program_version, "algorithm": project.algorithm_id,
        "result_sha256": project.result_sha256, "protocol": project.calculation_protocol,
        "statistic": "mission_mean_per_day" if daily else "channel_maxima_per_second",
        "duration_days": days, "forms": forms,
    }
