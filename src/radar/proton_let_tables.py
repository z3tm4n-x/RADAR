"""Report-only proton LET diagnostics for any source, including unavailable cases."""

import json
from collections.abc import Mapping

from radar.core.types import AssessmentMode, LetSpectrumRole, Particle, RadiationSource
from radar.core.units import Unit
from radar.output_tables import (
    OutputTable,
    OutputTableColumn,
    OutputTableKind,
    output_table_from_rows,
    spectrum_output_table,
)
from radar.shielding.proton_let_diagnostic import ProtonLetDiagnostic


def proton_let_diagnostic_output_table(
    *,
    table_id: str,
    diagnostic: ProtonLetDiagnostic,
    mode: AssessmentMode,
    source: RadiationSource,
    thickness: float,
    metadata: Mapping[str, str],
) -> OutputTable:
    source_title = {
        RadiationSource.SEP: "СКЛ",
        RadiationSource.GCR: "ГКЛ",
        RadiationSource.ERB: "ЕРПЗ",
    }[source]
    title = f"{source_title}. Диагностический ЛПЭ-спектр протонов в кремнии за Al-защитой"
    cumulative = mode is AssessmentMode.CUMULATIVE
    meta = {
        **metadata,
        "stage": "let_conversion",
        "let_target": "Si",
        "component": "proton_let_diagnostic",
        "diagnostic_only": "true",
        "normative_export_allowed": "false",
        "let_dataset_ref": "stopping/proton_si_let.csv",
        "stopping_component_used": "electronic_only",
        "energy_integral_unit": "cm^-2" if cumulative else "cm^-2 s^-1",
    }
    for key, value in (
        ("covered_energy_integral", diagnostic.covered_energy_integral),
        ("omitted_energy_integral", diagnostic.omitted_energy_integral),
    ):
        if value is not None:
            meta[key] = format(value, ".17g")
    if diagnostic.spectrum is not None:
        return spectrum_output_table(
            table_id=table_id,
            title=title,
            spectrum=diagnostic.spectrum,
            metadata=meta,
        )
    meta.update(
        {
            "availability": "unavailable",
            "completeness": "incomplete",
            "shielding_areal_density_g_cm2": format(thickness, ".17g"),
            "shielding_material": "Al",
            "location": "behind_shield",
            "incomplete_reasons": json.dumps(diagnostic.reasons, ensure_ascii=False),
            "let_role": LetSpectrumRole.PROTON_DIAGNOSTIC.value,
            "source": source.value,
            "particle": Particle.PROTON.value,
            "assessment_mode": mode.value,
        }
    )
    unit = Unit.DIFFERENTIAL_LET_FLUENCE if cumulative else Unit.DIFFERENTIAL_LET_FLUX
    return output_table_from_rows(
        table_id=table_id,
        title=title,
        kind=OutputTableKind.SPECTRUM,
        columns=(
            OutputTableColumn("x", "ЛПЭ", Unit.LET.value),
            OutputTableColumn("value", "Дифференциальный ЛПЭ-спектр", unit.value),
        ),
        rows=(),
        metadata=meta,
    )
