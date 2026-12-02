"""Ordinary output tables for explicit bounded HZE transport and missing cases."""
from __future__ import annotations

from radar.core.products import SpectrumProduct
from radar.core.types import AssessmentMode, Particle, RadiationProductKind, RadiationSource
from radar.output_tables import (
    OutputTable, OutputTableColumn, OutputTableKind, TableCell,
    output_table_from_rows, spectrum_output_table,
)
from radar.pipelines.srim_hze import SrimHzePipelineResult
from radar.pipelines.catima_hze import CatimaHzePipelineResult
from radar.proton_let_tables import proton_let_diagnostic_output_table
from radar.shielding.proton_let_diagnostic import ProtonLetDiagnostic, calculate_proton_let_diagnostic
from radar.shielding.proton_si_let import ProtonSiLetTable


def srim_shielding_output_tables(
    *, source: RadiationSource, native_result: SrimHzePipelineResult,
    shielded_products: tuple[SpectrumProduct, ...], let_products: tuple[SpectrumProduct, ...],
) -> tuple[OutputTable, ...]:
    """Compatibility wrapper retaining the original SRIM table identifiers."""
    return hze_shielding_output_tables(
        source=source, native_result=native_result, shielded_products=shielded_products,
        let_products=let_products, backend_id="srim_observed_bounded",
    )


def hze_shielding_output_tables(
    *, source: RadiationSource, native_result: SrimHzePipelineResult | CatimaHzePipelineResult,
    shielded_products: tuple[SpectrumProduct, ...], let_products: tuple[SpectrumProduct, ...],
    backend_id: str, diagnostic_proton_si: ProtonSiLetTable | None = None,
) -> tuple[OutputTable, ...]:
    """Export spectra plus a non-normalized particle balance for each HZE case.

    Missing tables yield null numeric entries, never a fabricated zero. This
    ledger describes the finite upstream source interval, not unknown tails.
    Proton energy products remain separately identifiable by particle metadata.
    """
    if ((backend_id == "srim_observed_bounded" and not isinstance(native_result, SrimHzePipelineResult))
            or (backend_id == "catima_bounded" and not isinstance(native_result, CatimaHzePipelineResult))
            or backend_id not in ("srim_observed_bounded", "catima_bounded")):
        raise ValueError("HZE result and declared backend must agree.")
    if not native_result.cases or any(case.source is not source for case in native_result.cases):
        raise ValueError("An output batch must contain native cases for exactly one source.")
    shields = {case.thickness_g_cm2 for case in native_result.cases}
    if len(shields) != 1:
        raise ValueError("Output tables require one shield per batch.")
    thickness = next(iter(shields))
    provider = "srim" if backend_id == "srim_observed_bounded" else "catima"
    prefix = f"{source.value}_{provider}_al_{thickness!r}_{native_result.assessment_mode.value}"
    metadata = {
        "hze_backend": backend_id, "status": "INCOMPLETE",
        "normative_export_allowed": "false", "thickness_g_cm2": repr(thickness),
        "assessment_mode": native_result.assessment_mode.value,
        "no_legacy_hze_fallback": "true", "time_factor": "none",
    }
    tables = []
    for category, products in (("energy", shielded_products), ("let", let_products)):
        for index, product in enumerate(products):
            spectrum = product.spectrum
            if (spectrum.source is not source
                    or spectrum.assessment_mode is not native_result.assessment_mode
                    or spectrum.shielding is None
                    or spectrum.shielding.areal_density_g_cm2 != thickness):
                raise ValueError("Output product source, mode or shield differs from native batch.")
            tables.append(spectrum_output_table(
                table_id=f"{prefix}_{category}_{index}",
                title=product.label or f"{source.value} {category} Al {thickness:g} g/cm2",
                spectrum=spectrum, metadata=metadata,
            ))
    if diagnostic_proton_si is not None:
        # Native HZE replaces the heavy-ion path only. Select the same-run
        # shielded TOTAL protons, never a bare primary or an HZE LET product.
        mode = native_result.assessment_mode
        kind = (RadiationProductKind.MISSION_FLUENCE if mode is AssessmentMode.CUMULATIVE
                else (RadiationProductKind.PEAK_FLUX if source is RadiationSource.SEP
                      else RadiationProductKind.MAXIMUM_FLUX))
        total_marker = f"{source.value}_proton_al_shielding_primary_survival_secondary"
        totals = [(i, p) for i, p in enumerate(shielded_products)
                  if p.spectrum.particle is Particle.PROTON and p.kind is kind
                  and total_marker in p.spectrum.model.split("+")]
        diag_meta = {**metadata, "input_component": f"{source.value}_proton_total_energy_behind_al"}
        if len(totals) == 1:
            i, p = totals[0]
            diagnostic = calculate_proton_let_diagnostic(p.spectrum, diagnostic_proton_si)
            diag_meta["input_table_id"] = f"{prefix}_energy_{i}"
        else:
            diagnostic = ProtonLetDiagnostic(None, (
                f"expected one selected shielded TOTAL {source.value} proton input; found {len(totals)}",
            ))
        tables.append(proton_let_diagnostic_output_table(
            table_id=f"{prefix}_{source.value}_proton_let_behind_al",
            diagnostic=diagnostic, mode=mode, source=source, thickness=thickness, metadata=diag_meta,
        ))
    # Keep individual-ion LET available without adding it a second time to the
    # aggregate assessment product. Table labels/roles distinguish the two.
    for case in native_result.cases:
        if case.let_product is not None:
            tables.append(spectrum_output_table(
                table_id=f"{prefix}_let_z{case.z}_{case.source_kind.value}",
                title=case.let_product.label or f"{source.value} Z={case.z} LET",
                spectrum=case.let_product.spectrum,
                metadata={**metadata, "assessment_aggregate": "false"},
            ))

    # Integral units follow the source contract. There is deliberately no SAS
    # multiplication, normalizing to represented mass, or rate-to-count conversion.
    unit = "cm^-2 s^-1" if native_result.assessment_mode is AssessmentMode.PEAK else "cm^-2"
    columns = (
        OutputTableColumn("z", "Z"), OutputTableColumn("kind", "Вид результата"),
        OutputTableColumn("source_integral", "Входной интеграл", unit),
        OutputTableColumn("supported_exit_integral", "Выход в области Al-таблицы", unit),
        OutputTableColumn("represented_integral", "На энергетической сетке", unit),
        OutputTableColumn("outside_al_domain_integral", "Вход вне области Al-таблицы", unit),
        OutputTableColumn("unresolved_low_residual_integral", "Остаток ниже нижней границы", unit),
        OutputTableColumn("below_output_window_integral", "Ниже выходной сетки энергии", unit),
        OutputTableColumn("above_output_window_integral", "Выше выходной сетки энергии", unit),
        OutputTableColumn("mapped_let_integral", "На сетке ЛПЭ", unit),
        OutputTableColumn("outside_si_domain_integral", "Выход вне области Si-таблицы", unit),
        OutputTableColumn("below_let_window_integral", "Ниже сетки ЛПЭ", unit),
        OutputTableColumn("above_let_window_integral", "Выше сетки ЛПЭ", unit),
        OutputTableColumn("outside_al_fraction", "Доля входа вне Al-таблицы", "1"),
        OutputTableColumn("unresolved_low_fraction", "Доля с неопределённым низким остатком", "1"),
        OutputTableColumn("balance_residual", "Невязка баланса частиц по энергии", unit),
        OutputTableColumn("let_balance_residual", "Невязка ЛПЭ-баланса", unit),
        OutputTableColumn("dataset_ref", "Данные Al/Si"),
        OutputTableColumn("status", "Статус"), OutputTableColumn("reasons", "Ограничения"),
    )
    rows: list[dict[str, TableCell]] = []
    for case in native_result.cases:
        transport = case.transport
        ledger = transport.ledger if transport is not None else None
        let = case.let_result.ledger if case.let_result is not None else None
        row: dict[str, TableCell] = {column.key: None for column in columns}
        row.update(z=case.z, kind=case.source_kind.value, status="INCOMPLETE",
                   reasons="; ".join(case.incomplete_reasons))
        if ledger is not None:
            for key in (
                "source_integral", "supported_exit_integral", "represented_integral",
                "outside_al_domain_integral", "unresolved_low_residual_integral",
                "below_output_window_integral", "above_output_window_integral", "balance_residual",
            ):
                row[key] = getattr(ledger, key)
            if ledger.source_integral > 0:
                row["outside_al_fraction"] = ledger.outside_al_domain_integral / ledger.source_integral
                row["unresolved_low_fraction"] = (
                    ledger.unresolved_low_residual_integral / ledger.source_integral)
            assert transport is not None
            row["dataset_ref"] = transport.table.dataset_ref
        if let is not None:
            row.update(
                mapped_let_integral=let.mapped_integral,
                outside_si_domain_integral=let.outside_si_domain_integral,
                below_let_window_integral=let.below_let_window_integral,
                above_let_window_integral=let.above_let_window_integral,
                let_balance_residual=let.balance_residual,
            )
        rows.append(row)
    tables.append(output_table_from_rows(
        table_id=f"{prefix}_support_ledger", title=f"{source.value}: баланс HZE, Al {thickness:g} г/см²",
        kind=OutputTableKind.SUMMARY, columns=columns, rows=rows,
        metadata={**metadata, "source_tails_known": "false",
                  "stopped_particle_classification_established": "false"},
    ))
    return tuple(tables)
