"""One output column per Appendix B.9 ion. Never add display zeros to transport."""

from collections.abc import Sequence
import json
from math import isfinite

from radar.core.types import AssessmentMode
from radar.core.units import Unit
from radar.output_tables import OutputTable, OutputTableKind, TableCell
from radar.sep.hze_spectrum import OST_SEP_HZE_B9_RESOURCE
from radar.sep.model import ost_sep_table_ions


def _number(value: TableCell) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError("Недопустимое значение в спектре ТЗЧ СКЛ.")
    return float(value)


def _fmt(value: float) -> str:
    return ("0" if value == 0 else str(value)).replace(".", ",")


def sep_ion_tsv(
    tables: Sequence[OutputTable], *, mode: AssessmentMode, view: str, depth: float | None,
) -> str:
    """Pivot one saved SEP spectrum per active ion on its original energy or LET grid."""
    if view == "orbit":
        if depth is not None:
            raise ValueError("Спектр на орбите не имеет толщины Al.")
    elif view not in ("energy", "let") or depth is None or not isfinite(depth) or depth < 0:
        raise ValueError("Для энергии или ЛПЭ за защитой укажите --al в г/см².")

    peak = mode is AssessmentMode.PEAK
    if view == "let":
        axis, x_unit = "linear_energy_transfer", Unit.LET
        y_unit = Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE
        axis_title = "ЛПЭ Si, МэВ·см²/мг"
    else:
        axis, x_unit = "kinetic_energy_per_nucleon", Unit.MEV_PER_NUCLEON
        y_unit = (Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY if peak
                  else Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY)
        axis_title = "Энергия, МэВ/нуклон"

    ions = ost_sep_table_ions()
    required = {r.z: r.symbol for r in ions if r.relative_abundance > 0}
    columns: dict[int, tuple[float, ...]] = {}
    grid: tuple[float, ...] = ()
    edges: tuple[float, ...] = ()
    incomplete = False
    for table in tables:
        m = dict(table.metadata)
        if not (table.kind == OutputTableKind.SPECTRUM and m.get("source") == "sep"
                and m.get("particle") == "hze" and m.get("species_aggregate") == "false"
                and m.get("assessment_mode") == mode and m.get("axis_kind") == axis
                and m.get("location") == ("on_orbit" if depth is None else "behind_shield")):
            continue
        if depth is not None and float(m["shielding_areal_density_g_cm2"]) != depth:
            continue
        refs = json.loads(m.get("model_dataset_refs", "[]"))
        if not isinstance(refs, list) or OST_SEP_HZE_B9_RESOURCE not in refs:
            raise ValueError("Состав СКЛ не подтверждён таблицей Б.9. Нулевые столбцы не добавлены.")
        z = int(m["species_z"])
        if z in columns or z not in required or m.get("species_symbol") != required[z]:
            raise ValueError(f"{table.table_id}: повтор или неверный ион Б.9.")
        if ([(c.key, c.unit) for c in table.columns] != [("x", x_unit), ("value", y_unit)]
                or m.get("angular_basis") != "omnidirectional_4pi"
                or m.get("ordinate_basis") != ("point_sample" if depth is None else "bin_average")
                or (depth is not None and m.get("shielding_material") not in ("Al", "aluminium"))):
            raise ValueError(f"{table.table_id}: несовместимые единицы или вид спектра.")
        x = tuple(_number(row.cells[0]) for row in table.rows)
        bins = tuple(_number(v) for v in json.loads(m.get("bin_edges", "[]")))
        if (not x or any(a >= b for a, b in zip(x, x[1:]))
                or (depth is None and bins)
                or (depth is not None and (len(bins) != len(x) + 1
                    or not all(a < v < b for a, v, b in zip(bins, x, bins[1:]))))
                or (columns and (x != grid or bins != edges))):
            raise ValueError("Нет общей исходной сетки ТЗЧ СКЛ. Интерполяция не выполняется.")
        grid, edges = x, bins
        columns[z] = tuple(_number(row.cells[1]) for row in table.rows)
        incomplete |= m.get("completeness") != "complete"
    if not columns:
        raise ValueError("Нет индивидуальных спектров СКЛ для выбранного режима и защиты.")

    location = "на орбите" if depth is None else f"Al {_fmt(depth)} г/см²"
    statistic = "Пиковый поток" if peak else "Флюенс за САС"
    zeros = ", ".join(r.symbol for r in ions if r.relative_abundance == 0)
    missing = [symbol for z, symbol in required.items() if z not in columns]
    lines = [f"ТЗЧ СКЛ, {location}. {statistic}, {y_unit.value}. {zeros}: K = 0 по Б.9."]
    if x_unit == Unit.LET:
        lines[0] += " Плотность средняя по интервалу; ЛПЭ — метка канала."
    if incomplete or missing:
        lines.append("INCOMPLETE" + (": нет данных для " + ", ".join(missing) + " (—)" if missing else ""))
    header = ["От", "До", axis_title] if edges else [axis_title]
    lines.append("\t".join(header + [r.symbol for r in ions]))
    for i, point in enumerate(grid):
        cells = [_fmt(edges[i]), _fmt(edges[i + 1])] if edges else []
        cells.append(_fmt(point))
        for ion in ions:
            if ion.relative_abundance == 0:
                cells.append("0")
            else:
                cells.append(_fmt(columns[ion.z][i]) if ion.z in columns else "—")
        lines.append("\t".join(cells))
    return "\n".join(lines) + "\n"
