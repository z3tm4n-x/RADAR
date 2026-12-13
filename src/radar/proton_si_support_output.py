"""Compare supported parts of the same represented proton fluence, not dose totals."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from radar.core.products import SpectrumProduct
from radar.core.types import (
    AssessmentMode, RadiationSource, SpectrumLocation, SpectrumOrdinateBasis,
)
from radar.dose.inputs import select_erb_electron_shieldose2_inputs, select_proton_dose_inputs
from radar.dose.proton_support import assess_proton_dose_support
from radar.output_tables import (
    OutputTable, OutputTableColumn, OutputTableKind, TableCell, output_table_from_rows,
)
from radar.shielding.proton_si_let import ProtonSiLetTable
from radar.shielding.resources import load_normative_proton_si_let_table
from radar.validation.pstar_silicon import PSTAR_SILICON_SHA256, load_pstar_silicon

SUPPORT_TABLE_ID = "proton_si_dose_support"
_COLUMNS = tuple(OutputTableColumn(*spec) for spec in (
    ("source", "Источник", ""),
    ("thickness_g_cm2", "Алюминиевая защита", "g/cm2"),
    ("table", "Таблица торможения в Si", ""),
    ("status", "Покрытие представленного спектра", ""),
    ("reason", "Причина недоступности", ""),
    ("upstream_completeness", "Статус входного спектра", ""),
    ("table_min_mev", "Нижняя энергия таблицы", "MeV"),
    ("table_max_mev", "Верхняя энергия таблицы", "MeV"),
    ("positive_min_mev", "Нижняя граница ненулевых интервалов", "MeV"),
    ("positive_max_mev", "Верхняя граница ненулевых интервалов", "MeV"),
    ("fluence_total_cm2", "Представленный флюенс", "cm^-2"),
    ("fluence_below_cm2", "Ниже таблицы", "cm^-2"),
    ("fluence_covered_cm2", "В пределах таблицы", "cm^-2"),
    ("fluence_above_cm2", "Выше таблицы", "cm^-2"),
    ("uncovered_fluence_percent", "Доля флюенса вне таблицы (не доля дозы)", "%"),
    ("covered_dose_rad", "Вклад только в пределах этой таблицы", "rad(Si)"),
    ("common_min_mev", "Начало общего диапазона таблиц", "MeV"),
    ("common_max_mev", "Конец общего диапазона таблиц", "MeV"),
    ("common_window_dose_rad", "Вклад в общем диапазоне обеих таблиц", "rad(Si)"),
))


def _row(
    source: RadiationSource, thickness: float, name: str, table: ProtonSiLetTable | None,
    load_error: str | None, matches: tuple[SpectrumProduct, ...],
    common: tuple[float, float] | None,
) -> tuple[dict[str, TableCell], str | None]:
    """Return display cells plus a refusal, independent of how cells are rendered."""
    row: dict[str, TableCell] = dict.fromkeys(column.key for column in _COLUMNS)
    row.update(source=source.value, thickness_g_cm2=thickness, table=name, status="unavailable")
    if table is not None:
        row.update(table_min_mev=table.energy_mev[0], table_max_mev=table.energy_mev[-1])
    if common is not None:
        row.update(common_min_mev=common[0], common_max_mev=common[1])
    if len(matches) != 1:
        reason = "missing shielded proton product" if not matches else "ambiguous products"
        row.update(reason=reason)
        return row, reason
    product, = matches
    spec = product.spectrum
    row["upstream_completeness"] = spec.completeness.value if spec.completeness else "unspecified"
    if table is None:
        row.update(reason=load_error)
        return row, load_error or "stopping table unavailable"
    try:
        result = assess_proton_dose_support(product, table=table)
        common_rad = None if common is None else (
            result.covered_dose_rad if common == result.table_domain_mev
            else assess_proton_dose_support(product, table=table, window_mev=common).covered_dose_rad
        )
    except ValueError as exc:
        row.update(reason=str(exc))
        return row, str(exc)
    if not result.positive_bins:
        status = "zero_represented_fluence"
    elif result.covered_dose_rad is None:
        status = "no_overlap"
    elif result.has_uncovered_positive_fluence:
        status = "partial"
    else:
        status = "covered"
    positive = result.positive_domain_mev
    row.update(
        status=status, positive_min_mev=positive[0] if positive else None,
        positive_max_mev=positive[1] if positive else None,
        fluence_total_cm2=result.fluence_total_cm2, fluence_below_cm2=result.fluence_below_cm2,
        fluence_covered_cm2=result.fluence_covered_cm2, fluence_above_cm2=result.fluence_above_cm2,
        uncovered_fluence_percent=(
            (result.fluence_below_cm2 + result.fluence_above_cm2) / result.fluence_total_cm2 * 100
            if result.fluence_total_cm2 else None
        ),
        covered_dose_rad=result.covered_dose_rad, common_window_dose_rad=common_rad,
    )
    if result.has_uncovered_positive_fluence:
        return row, ("proton Si electronic LET dose domain is incomplete: "
                     f"positive bins extend outside {result.table_domain_mev} MeV")
    return row, None


@dataclass(frozen=True)
class ProtonDoseAssessmentInputs:
    report: OutputTable
    working_table: ProtonSiLetTable | None
    refusal_reasons: tuple[str, ...]


def _mission_issues(product: SpectrumProduct, mission_duration_s: float) -> tuple[str, ...]:
    issues = product.production_contract_violations()
    if product.spectrum.mission_duration_s != mission_duration_s:
        issues += ("mission duration differs from the requested SAS",)
    if product.spectrum.incomplete_reasons:
        issues += product.spectrum.incomplete_reasons
    return issues


def erb_electron_assessment_issues(
    products: tuple[SpectrumProduct, ...], *, mission_duration_s: float,
) -> tuple[str, ...]:
    """Check all incident electron inputs the SHIELDOSE-2 backend would consume."""
    selected = select_erb_electron_shieldose2_inputs(products)
    label = "ERB electron SHIELDOSE-2"
    if len(selected) != 1:
        return (f"{label}: expected exactly one on-orbit mission fluence, found {len(selected)}",)
    product, = selected
    s = product.spectrum
    issues = list(_mission_issues(product, mission_duration_s))
    if s.location is not SpectrumLocation.ON_ORBIT or s.shielding is not None:
        issues.append("expected ON_ORBIT without shielding")
    if s.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE:
        issues.append("expected point samples for SHIELDOSE-2 interpolation")
    if s.x[0] <= 0 or sum(v > 0 for v in s.y) < 2:
        issues.append("SHIELDOSE-2 requires positive kinetic energies and >=2 positive samples")
    return tuple(f"{label}: {issue}" for issue in issues)


def prepare_proton_dose_assessment(
    *, thicknesses_g_cm2: tuple[float, ...],
    products_by_thickness: Mapping[float, tuple[SpectrumProduct, ...]],
    mission_duration_s: float,
) -> ProtonDoseAssessmentInputs:
    """Assess CATIMA only. No reference table is loaded during a calculation."""
    return _proton_si_support(
        thicknesses_g_cm2=thicknesses_g_cm2, products_by_thickness=products_by_thickness,
        mission_duration_s=mission_duration_s, compare_pstar=False,
    )


def _proton_si_support(
    *, thicknesses_g_cm2: tuple[float, ...],
    products_by_thickness: Mapping[float, tuple[SpectrumProduct, ...]],
    mission_duration_s: float | None,
    compare_pstar: bool,
) -> ProtonDoseAssessmentInputs:
    tables: dict[str, ProtonSiLetTable | None] = {}
    errors: dict[str, str] = {}
    loaders = {"catima": load_normative_proton_si_let_table}
    if compare_pstar:
        loaders["pstar_1_2"] = load_pstar_silicon
    for name, load in loaders.items():
        try:
            tables[name] = load()
        except (OSError, ValueError) as exc:
            tables[name] = None
            errors[name] = str(exc) or type(exc).__name__
    domains = [(table.energy_mev[0], table.energy_mev[-1]) for table in tables.values() if table]
    common = None
    if len(domains) == 2:
        bounds = max(lo for lo, _ in domains), min(hi for _, hi in domains)
        if bounds[0] < bounds[1]:
            common = bounds
    rows = []
    reasons: list[str] = []
    for thickness, inputs in products_by_thickness.items():
        if thickness not in thicknesses_g_cm2 and select_proton_dose_inputs(inputs):
            reasons.append(f"unexpected backend proton product at {thickness:g} g/cm2")
    for thickness in thicknesses_g_cm2:
        products = select_proton_dose_inputs(products_by_thickness.get(thickness, ()))
        for source in (RadiationSource.SEP, RadiationSource.GCR, RadiationSource.ERB):
            label = f"source={source.value}, shielding={thickness:g} g/cm2"
            candidates = tuple(p for p in products if p.spectrum.source is source)
            matches = tuple(
                p for p in candidates if p.spectrum.assessment_mode is AssessmentMode.CUMULATIVE
                and p.spectrum.location is SpectrumLocation.BEHIND_SHIELD
                and (shield := p.spectrum.shielding) is not None
                and shield.material.strip().casefold() in {"al", "aluminum", "aluminium"}
                and shield.areal_density_g_cm2 == thickness
            )
            if len(candidates) != len(matches):
                reasons.append(f"{label}: backend-selected proton has wrong mode, location or shield")
            if len(matches) == 1 and mission_duration_s is not None:
                reasons.extend(
                    f"{label}: {s}" for s in _mission_issues(matches[0], mission_duration_s)
                )
            for name, table in tables.items():
                row, refusal = _row(
                    source, thickness, name, table, errors.get(name), matches, common,
                )
                rows.append(row)
                if name == "catima" and refusal is not None:
                    reasons.append(f"{label}: {refusal}")
    report = output_table_from_rows(
        table_id=SUPPORT_TABLE_ID, title="Покрытие протонного флюенса таблицами торможения в Si",
        kind=OutputTableKind.SUMMARY, columns=_COLUMNS, rows=rows,
        metadata={
            "status": "diagnostic", "included_in_total": "false", "normative_export_allowed": "false",
            "assessment_mode": AssessmentMode.CUMULATIVE.value, "stopping": "electronic_only",
            "domain": "represented_bin_edges_only", "extrapolation": "none",
            "proton_stopping": "catima",
            **({"pstar_reference_sha256": PSTAR_SILICON_SHA256} if compare_pstar else {}),
        },
    )
    return ProtonDoseAssessmentInputs(report, tables["catima"], tuple(reasons))


def proton_si_dose_support_table(
    *, thicknesses_g_cm2: tuple[float, ...],
    products_by_thickness: Mapping[float, tuple[SpectrumProduct, ...]],
) -> OutputTable:
    """Explicit CATIMA vs PSTAR diagnostic only, never a production dose input."""
    return _proton_si_support(
        thicknesses_g_cm2=thicknesses_g_cm2, products_by_thickness=products_by_thickness,
        mission_duration_s=None, compare_pstar=True,
    ).report
