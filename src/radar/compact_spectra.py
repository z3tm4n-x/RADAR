"""Copy-ready views of saved spectra; never solver inputs."""

from __future__ import annotations

from collections.abc import Sequence
import json
from math import fsum, isclose, isfinite

from radar.core.constants import PROTON_BAND_EDGES_MEV
from radar.core.spectra import Spectrum1D, let_integral_above
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.output_tables import OutputTable, OutputTableKind, TableCell
from radar.project_file import ProjectFile
from radar.shielding.primary_balance import source_count
from radar.spectral_balance import _curve
from radar.spectral_coverage import _inputs, spectral_coverage_table

_NAMES = {"sep": "СКЛ", "gcr": "ГКЛ", "erb": "ЕРПЗ"}
_BREAKS = (0.03, 0.1, 0.3, *PROTON_BAND_EDGES_MEV)


def _number(value: TableCell) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Ожидалось числовое значение спектра.")
    return float(value)


def _spectrum(t: OutputTable, m: dict[str, str], unit: Unit) -> Spectrum1D:
    if [(c.key, c.unit) for c in t.columns] != [("x", Unit.MEV), ("value", unit)]:
        raise ValueError(f"{t.table_id}: неверные столбцы или единицы протонного спектра.")
    if m.get("angular_basis") != "omnidirectional_4pi":
        raise ValueError(f"{t.table_id}: не подтверждена угловая нормировка.")
    edges = json.loads(m["bin_edges"]) if "bin_edges" in m else None
    if edges is not None and not isinstance(edges, list):
        raise ValueError(f"{t.table_id}: неверный формат границ интервалов.")
    s = Spectrum1D(
        x=tuple(_number(r.cells[0]) for r in t.rows),
        y=tuple(_number(r.cells[1]) for r in t.rows),
        x_unit=Unit.MEV, y_unit=unit, quantity=SpectrumQuantity(m["quantity"]),
        particle=Particle.PROTON, source=RadiationSource(m["source"]), model=m["model"],
        ordinate_basis=SpectrumOrdinateBasis(m["ordinate_basis"]),
        bin_edges=None if edges is None else tuple(_number(x) for x in edges),
    )
    axis = s.bin_edges or s.x
    if len(axis) < 2 or axis[0] < 0:
        raise ValueError(f"{t.table_id}: неверный энергетический диапазон.")
    return s


def _depth(m: dict[str, str]) -> float:
    if m["location"] == "on_orbit":
        if "shielding_areal_density_g_cm2" in m:
            raise ValueError("Спектр до защиты содержит толщину защиты.")
        return -1.0
    if (m.get("shielding_material") not in {"aluminium", "Al"}
            or m.get("shield_material", "Al") != "Al"
            or m.get("shield_geometry", "centered_spherical_shell") != "centered_spherical_shell"):
        raise ValueError("Ожидалась сферическая защита из алюминия.")
    d = float(m.get("shielding_areal_density_g_cm2", "nan"))
    if not isfinite(d) or d < 0:
        raise ValueError("Не задана корректная толщина алюминия.")
    return d


def _fmt(value: float) -> str:
    return format(value, ".7g").replace(".", ",")


def limited_support(m: dict[str, str]) -> bool:
    """A missing map contribution cannot establish a physical zero."""
    return (m.get("radbelt_map_support") in {"limited", "unavailable"}
            or m.get("radbelt_trace_support") in {"partial_contribution", "unavailable"}
            or "radbelt_unavailable_bins_zero_based" in m
            or m.get("appendix_e_support") in {"unavailable", "partial_contribution"})


def _check_let_support(ledger: OutputTable | None) -> None:
    """Do not present a missing ion or truncated transport window as a measured zero."""
    if not ledger or not ledger.rows:
        raise ValueError("Нет баланса ТЗЧ CATIMA для проверки полноты спектра.")
    keys = [c.key for c in ledger.columns]
    tails = ("outside_al_domain_integral", "below_output_window_integral",
             "above_output_window_integral", "outside_si_domain_integral",
             "below_let_window_integral", "above_let_window_integral")
    for row in ledger.rows:
        fields = dict(zip(keys, row.cells, strict=True))
        if fields.get("input_case") == "model_zero":
            continue
        if fields.get("input_case") != "transported" or any(fields.get(k) != 0 for k in tails):
            raise ValueError(f"{ledger.table_id}: пропущен ион или обрезан диапазон переноса ТЗЧ.")


def _let_column(
    table: OutputTable, edges: tuple[float, ...], peak: bool, cuts: tuple[float, ...],
) -> list[float]:
    meta = dict(table.metadata)
    if meta["source"] == "sep+gcr":
        sources = [p.get("source") for p in _inputs(meta)]
        valid = (sources in (["sep", "gcr"], ["gcr", "sep"]) and meta.get("let_target") == "Si"
                 and meta.get("temporal_semantics") ==
                 ("sum_of_source_peak_envelopes" if peak else "mission_fluence_sum"))
    else:
        basis = "sep_peak" if meta["source"] == "sep" else "source_maximum"
        valid = (meta.get("hze_backend") == "catima_bounded"
                 and meta.get("axis_kind") == "linear_energy_transfer"
                 and meta.get("temporal_basis") == (basis if peak else "mission_total")
                 and meta.get("quantity") == ("let_differential_flux" if peak else "let_differential_fluence"))
    unit = Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE
    axis, values = _curve(table)
    if axis != edges:
        raise ValueError("Сетки ЛПЭ не совпадают. Повторите run с --let-threshold в новый --output.")
    if (not valid or [c.unit for c in table.columns] != [Unit.LET, unit]
            or meta.get("let_target", "Si") != "Si"
            or meta.get("angular_basis") != "omnidirectional_4pi"
            or meta.get("ordinate_basis") != "bin_average"
            or meta.get("shield_geometry", "centered_spherical_shell") != "centered_spherical_shell"):
        raise ValueError(f"{table.table_id}: несовместимые параметры спектра ЛПЭ ТЗЧ.")
    return [let_integral_above(axis, values, cut) for cut in cuts]


def let_threshold_tsv(project: ProjectFile, thresholds: tuple[float, ...]) -> str:
    """Integrate only complete HZE Si bins from the selected mode and Al depth."""
    result, transport = project.calculation_result, project.hze_transport
    if not thresholds or result is None or result.has_errors():
        raise ValueError("Для порогов ЛПЭ укажите пороги и проект с успешным расчётом.")
    if transport is None or transport.backend_id != "catima_bounded":
        raise ValueError("Для порогов ЛПЭ нужен расчёт ТЗЧ CATIMA.")
    edges = transport.let_edges
    if not edges or edges[0] != 0. or edges[-1] != 1000.:
        raise ValueError("Нужна полная сетка ЛПЭ 0–1000. Повторите run с --let-threshold в новый --output.")
    peak = result.config.assessment_mode is AssessmentMode.PEAK
    statistic = ("Максимальная плотность потока, см⁻²·с⁻¹. Сумма максимумов источников, "
                 "которые могут не совпадать по времени."
                 if peak else "Флюенс за САС, см⁻².")
    lines = [f"ТЗЧ в Si, ЛПЭ ≥ порога. {statistic}",
             "Al, г/см²\tПорог, МэВ·см²/мг\tСКЛ\tГКЛ\tСумма ТЗЧ\tСтатус"]

    tables = {t.table_id: t for t in result.output_tables}
    coverage = spectral_coverage_table(result)
    keys = [c.key for c in coverage.columns]
    columns = {}
    incomplete = set()
    for row in coverage.rows:
        entry = dict(zip(keys, row.cells, strict=True))
        item = entry["item"]
        if item not in (11, 12, 16):
            continue
        depth = entry["thickness_g_cm2"]
        if entry["status"] not in ("available", "incomplete"):
            raise ValueError(f"Нет однозначного спектра ЛПЭ №{item} за Al {depth} г/см².")
        if entry["status"] == "incomplete":
            incomplete.add(depth)
        table = tables[str(entry["table_id"])]
        if item in (11, 12):
            prefix = table.table_id.rsplit("_let_", 1)[0]
            _check_let_support(tables.get(prefix + "_support_ledger"))
        columns[depth, item] = _let_column(table, edges, peak, thresholds)
    for depth in result.config.shielding.thicknesses_g_cm2:
        status = "INCOMPLETE" if depth in incomplete else "COMPLETE"
        for cut, sep, gcr, total in zip(thresholds, *(columns[depth, i] for i in (11, 12, 16)), strict=True):
            if not isclose(sep + gcr, total, rel_tol=2e-11):
                raise ValueError(f"Нарушен баланс ЛПЭ ТЗЧ за Al {depth} г/см².")
            label = str(cut).removesuffix(".0").replace(".", ",")
            lines.append("\t".join((_fmt(depth), label, _fmt(sep), _fmt(gcr), _fmt(total), status)))
    return "\n".join(lines) + "\n"


def compact_proton_tsv(tables: Sequence[OutputTable], *, source: str, mode: str) -> str:
    """Group one project's differential proton tables by Al depth for copying to a document."""
    src = RadiationSource(source)
    cumulative = AssessmentMode(mode) is AssessmentMode.CUMULATIVE
    if cumulative:
        quantity = SpectrumQuantity.DIFFERENTIAL_FLUENCE
        title, unit, suffix = "Флюенс за САС", Unit.DIFFERENTIAL_FLUENCE, "см⁻²"
    elif src is RadiationSource.SEP:
        quantity = SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX
        title, unit, suffix = "Пиковый поток", Unit.DIFFERENTIAL_FLUX, "см⁻²·с⁻¹"
    else:
        quantity = SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
        title, unit, suffix = "Максимальный поток", Unit.DIFFERENTIAL_FLUX, "см⁻²·с⁻¹"

    spectra: dict[float, Spectrum1D] = {}
    endpoints: set[float] = set()
    incomplete = upper_bound = False
    limited: set[float] = set()
    for table in tables:
        m = dict(table.metadata)
        if not (table.kind == OutputTableKind.SPECTRUM and m.get("source") == source
                and m.get("particle") == "proton" and m.get("axis_kind") == "kinetic_energy"
                and m.get("quantity") == quantity and m.get("assessment_mode") == mode
                and m.get("location") in {"on_orbit", "behind_shield"}
                and m.get("component", "total") == "total"):
            continue
        d = _depth(m)
        if d in spectra:
            raise ValueError("Повторный спектр одного источника для одной толщины.")
        s = spectra[d] = _spectrum(table, m, unit)
        axis = s.bin_edges or s.x
        endpoints.update((axis[0], axis[-1]))
        incomplete |= m.get("completeness") != "complete"
        upper_bound |= "Primary MT3:" in m.get("incomplete_reasons", "")
        if limited_support(m):
            limited.add(d)
    if not spectra:
        raise ValueError("Нет дифференциальных спектров протонов для выбранного режима и источника.")

    # Never dilute a partial first or last group over a wider interval.
    edges = sorted(endpoints | {x for x in _BREAKS if min(endpoints) < x < max(endpoints)})
    bands = list(zip(edges, edges[1:]))
    split_bins = any(
        s.bin_edges is not None and any(
            s.bin_edges[0] < edge < s.bin_edges[-1] and edge not in s.bin_edges for edge in edges
        )
        for s in spectra.values()
    )
    header = ["От, МэВ", "До, МэВ"]
    rows = [[_fmt(a), _fmt(b)] for a, b in bands]
    total = ["Интеграл", suffix]
    for depth, s in sorted(spectra.items()):
        header.append("На орбите" if depth < 0 else f"Al {_fmt(depth)} г/см²")
        axis = s.bin_edges or s.x
        areas = []
        for row, (lo, hi) in zip(rows, bands, strict=True):
            if lo < axis[0] or hi > axis[-1]:
                row.append("—")
                continue
            area = source_count(s, lo, hi)
            areas.append(area)
            row.append("—" if depth in limited and area == 0 else _fmt(area / (hi - lo)))
        count = s.integral_conserved()
        if not isclose(fsum(areas), count, rel_tol=1e-10):
            raise ValueError("При объединении интервалов изменился интеграл спектра.")
        total.append("—" if depth in limited and count == 0 else _fmt(count))

    status = "INCOMPLETE" if incomplete or limited else "COMPLETE"
    lines = [f"Протоны {_NAMES[source]}. {title}, среднее по интервалу, {suffix}·МэВ⁻¹. {status}"]
    # Collapse only shared, explicit zero bands. A dash is not a zero.
    compact: list[list[str]] = []
    for row in rows:
        if compact and all(v == "0" for v in row[2:]) and compact[-1][2:] == row[2:]:
            compact[-1][1] = row[1]
        else:
            compact.append(row)
    lines.extend("\t".join(row) for row in (header, *compact, total))
    lines.append("Интеграл по представленным данным до округления. — нет данных.")
    if split_bins:
        lines.append("Границы групп пересекают исходные интервалы. Внутри них принято "
                     "постоянное значение; положение отсечения по таким группам не определяется.")
    if upper_bound:
        lines.append("Вне данных TENDL первичные протоны учтены без ядерного ослабления; "
                     "вклад вторичных на этом участке неизвестен.")
    if limited:
        lines.append("Неполное покрытие ЕРПЗ: нулевые значения не подтверждены и заменены на —.")
    return "\n".join(lines) + "\n"
