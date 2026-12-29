"""Account for the §6 spectral deliverables. Availability is not release approval."""

from __future__ import annotations

import json
from typing import NamedTuple

from radar.core.result import CalculationResult
from radar.core.types import AssessmentMode
from radar.core.units import Unit
from radar.output_tables import (
    OutputTable,
    OutputTableColumn,
    OutputTableKind,
    TableCell,
    output_table_from_rows,
)

COVERAGE_TABLE_ID = "required_spectral_coverage"


class _Requirement(NamedTuple):
    item: int
    product: str
    source: str
    family: str


_REQUIREMENTS = (
    _Requirement(6, "sep_proton_energy", "sep", "proton"),
    _Requirement(7, "gcr_proton_energy", "gcr", "proton"),
    _Requirement(8, "erb_proton_energy", "erb", "proton"),
    _Requirement(9, "all_proton_energy", "sep+gcr+erb", "proton"),
    _Requirement(10, "erb_electron_energy", "erb", "electron"),
    _Requirement(11, "sep_hze_let", "sep", "hze_let"),
    _Requirement(12, "gcr_hze_let", "gcr", "hze_let"),
    _Requirement(13, "sep_proton_let", "sep", "proton_let"),
    _Requirement(14, "gcr_proton_let", "gcr", "proton_let"),
    _Requirement(15, "erb_proton_let", "erb", "proton_let"),
    _Requirement(16, "all_hze_let", "sep+gcr", "hze_let"),
)


def _belongs(req: _Requirement, meta: dict[str, str]) -> bool:
    if meta.get("source") != req.source or meta.get("location") != "behind_shield":
        return False
    if "required_product" in meta or "+" in req.source:
        return (
            "+" in req.source
            and meta.get("required_product") == req.product
            and (
                (req.family == "proton" and meta.get("particle") == "proton")
                or (
                    req.family == "hze_let"
                    and meta.get("particle") == "hze"
                    and meta.get("let_role") == "hze_direct_ion"
                )
            )
        )
    particle = meta.get("particle")
    if req.family == "proton":
        if particle != "proton" or meta.get("axis_kind") != "kinetic_energy":
            return False
        # Native HZE output adapters retain exactly the ordinary total proton
        # product, identified by its physical model rather than a table index.
        component = meta.get("component")
        return component == "total" or (
            component is None
            and "hze_backend" in meta
            and f"{req.source}_proton_al_shielding_primary_survival_secondary"
            in meta.get("model", "").split("+")
        )
    if req.family == "electron":
        return particle == "electron" and meta.get("component") == "primary_csda"
    if req.family == "hze_let":
        return (
            particle == "hze"
            and meta.get("let_role") == "hze_direct_ion"
            and meta.get("species_aggregate") == "true"
        )
    return particle == "proton" and meta.get("let_role") == "proton_diagnostic"


def spectrum_shield_depth(meta: dict[str, str]) -> float | None:
    """Return Al depth only if all recorded material and depth tags agree."""
    values = [
        meta[key] for key in ("shielding_areal_density_g_cm2", "thickness_g_cm2") if key in meta
    ]
    try:
        parsed = [float(v) for v in values]
    except ValueError:
        return None
    if not parsed or (
        len(parsed) == 2 and parsed[0] != parsed[1] and values[1] != format(parsed[0], ".12g")
    ):
        return None
    materials = [
        meta[key].lower() for key in ("shield_material", "shielding_material") if key in meta
    ]
    if not materials or not all(
        material in ("al", "aluminium", "aluminum") for material in materials
    ):
        return None
    return parsed[0]


def _array(text: str) -> list[str]:
    try:
        value = json.loads(text)
    except ValueError:
        return [text]
    if isinstance(value, list) and all(isinstance(item, str) and item for item in value):
        return value
    return [text]


def _inputs(meta: dict[str, str]) -> list[dict[str, object]]:
    try:
        value = json.loads(meta.get("input_products", "null"))
    except ValueError:
        return []
    return value if isinstance(value, list) and all(isinstance(p, dict) for p in value) else []


def _contract_issues(
    req: _Requirement,
    table: OutputTable,
    meta: dict[str, str],
    mode: AssessmentMode,
) -> list[str]:
    """Dimension, source and time errors, independent of model qualification."""
    is_let = req.family.endswith("_let")
    x_unit = Unit.LET if is_let else Unit.MEV
    if mode is AssessmentMode.CUMULATIVE:
        y_unit = Unit.DIFFERENTIAL_LET_FLUENCE if is_let else Unit.DIFFERENTIAL_FLUENCE
    else:
        y_unit = Unit.DIFFERENTIAL_LET_FLUX if is_let else Unit.DIFFERENTIAL_FLUX
    units = {column.key: column.unit for column in table.columns}
    reasons: list[str] = []
    if units.get("x") != x_unit.value or units.get("value") != y_unit.value:
        reasons.append("unexpected axis/density units for this output and assessment mode")
    if table.rows:
        if "+" in req.source:
            expected_temporal = (
                "mission_fluence_sum"
                if mode is AssessmentMode.CUMULATIVE
                else "sum_of_source_peak_envelopes"
            )
            if meta.get("temporal_semantics") != expected_temporal:
                reasons.append("cross-source temporal semantics do not match selected mode")
            sources = [p.get("source") for p in _inputs(meta)]
            expected = req.source.split("+")
            if len(sources) != len(expected) or not all(
                sources.count(src) == 1 for src in expected
            ):
                reasons.append("input records do not cover the expected sources exactly once")
        else:
            if mode is AssessmentMode.CUMULATIVE:
                basis, quantity = (
                    "mission_total",
                    "let_differential_fluence" if is_let else "differential_fluence",
                )
            else:
                basis = "sep_peak" if req.source == "sep" else "source_maximum"
                quantity = (
                    "let_differential_flux"
                    if is_let
                    else (
                        "peak_differential_flux"
                        if req.source == "sep"
                        else "maximum_differential_flux"
                    )
                )
            if meta.get("quantity") != quantity or meta.get("temporal_basis") != basis:
                reasons.append("source quantity or temporal basis does not match selected mode")
    return reasons


def _status(
    req: _Requirement,
    table: OutputTable,
    meta: dict[str, str],
    mode: AssessmentMode,
) -> tuple[str, str]:
    # This receipt is part of the project checksum. Keep its legacy reasons and order.
    reasons = _array(meta["incomplete_reasons"]) if "incomplete_reasons" in meta else []
    reasons.extend(_contract_issues(req, table, meta, mode))
    if not table.rows:
        reasons.append("no numerical bins were emitted")
        status = "unavailable"
    elif meta.get("completeness") != "complete" or meta.get("status", "").lower() == "incomplete":
        if not reasons:
            reasons.append("completeness was not confirmed by the producer")
        status = "incomplete"
    else:
        status = "incomplete" if reasons else "available"
    return status, "; ".join(dict.fromkeys(reasons))


def _evidence(req: _Requirement, meta: dict[str, str]) -> str:
    evidence: dict[str, object] = {
        k: meta[k]
        for k in (
            "model",
            "let_dataset_ref",
        )
        if k in meta
    }
    if "model_dataset_refs" in meta:
        evidence["datasets"] = _array(meta["model_dataset_refs"])
    if "input_products" in meta:
        evidence["inputs"] = [
            {key: p[key] for key in ("source", "model", "datasets") if key in p}
            for p in _inputs(meta)
        ]
    if req.family == "hze_let" and "hze_backend" in meta:
        evidence["hze_backend"] = meta["hze_backend"]
    return json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))


def spectral_coverage_table(result: CalculationResult) -> OutputTable:
    """List 11 outcomes for every requested Al shield, in the selected mode only."""
    mode = result.config.assessment_mode
    indexed: dict[tuple[float, str], list[tuple[OutputTable, dict[str, str]]]] = {}
    native_context: dict[tuple[float, str], set[str]] = {}
    for table in result.output_tables:
        if table.kind is not OutputTableKind.SPECTRUM:
            continue
        meta = dict(table.metadata)
        if meta.get("assessment_mode") != mode.value:
            continue
        shield = spectrum_shield_depth(meta)
        if shield is None:
            continue
        if (backend := meta.get("hze_backend")) and meta.get("location") == "behind_shield":
            native_context.setdefault((shield, meta.get("source", "")), set()).add(backend)
        for req in _REQUIREMENTS:
            if _belongs(req, meta):
                indexed.setdefault((shield, req.product), []).append((table, meta))
    rows: list[dict[str, TableCell]] = []
    for shield in result.config.shielding.thicknesses_g_cm2:
        for req in _REQUIREMENTS:
            envelope = mode is AssessmentMode.PEAK and "+" in req.source
            diagnostic = req.family == "proton_let"
            role = (
                "diagnostic_peak_envelope"
                if envelope
                else "diagnostic_proton_let"
                if diagnostic
                else "assessment"
            )
            matches = indexed.get((shield, req.product), [])
            ids = ", ".join(table.table_id for table, _ in matches)
            evidence = ""
            if len(matches) == 1:
                table, meta = matches[0]
                status, reason = _status(req, table, meta, mode)
                evidence = _evidence(req, meta)
            elif matches:
                status, reason = "ambiguous", "multiple tables have the required signature"
            elif (
                diagnostic
                and req.source != "erb"
                and not result.config.methodology.include_mixed_let_diagnostic
            ):
                status, reason = (
                    "not_requested",
                    "publication of optional source LET diagnostics is disabled",
                )
            else:
                status, reason = (
                    "missing",
                    "no matching table for source, physical role, mode and Al shield",
                )
                if providers := native_context.get((shield, req.source)):
                    reason += "; source output uses explicit HZE backend: " + ", ".join(
                        sorted(providers)
                    )
            rows.append(
                dict(
                    item=req.item,
                    product=req.product,
                    source=req.source,
                    thickness_g_cm2=shield,
                    mode=mode.value,
                    role=role,
                    status=status,
                    table_id=ids or None,
                    blocks_required=not envelope and status != "available",
                    reason=reason or None,
                    evidence=evidence or None,
                )
            )
    return output_table_from_rows(
        table_id=COVERAGE_TABLE_ID,
        title="Покрытие спектральных выходов §6 ТЗ",
        kind=OutputTableKind.SUMMARY,
        columns=(
            OutputTableColumn("item", "№ по §6 ТЗ"),
            OutputTableColumn("product", "Выход"),
            OutputTableColumn("source", "Источник"),
            OutputTableColumn("thickness_g_cm2", "Защита Al", Unit.THICKNESS.value),
            OutputTableColumn("mode", "Режим"),
            OutputTableColumn("role", "Назначение"),
            OutputTableColumn("status", "Наличие и полнота"),
            OutputTableColumn("table_id", "Таблица результата"),
            OutputTableColumn("blocks_required", "Препятствует полному комплекту"),
            OutputTableColumn("reason", "Причина"),
            OutputTableColumn("evidence", "Прослеживаемость"),
        ),
        rows=rows,
        metadata={
            "contract": "RADAR_requirements_section_6_items_6_to_16",
            "assessment_mode": mode.value,
            "requested_shields_g_cm2": json.dumps(list(map(float, result.config.shielding.thicknesses_g_cm2))),
            "scope": "spectral_outputs_not_release_qualification",
        },
    )


def coverage_blocks_required_spectra(table: OutputTable) -> bool:
    """Whether the requested spectral roster is incomplete; false is NOT release approval."""
    if table.table_id != COVERAGE_TABLE_ID or not table.rows:
        raise ValueError("Expected the populated required spectral coverage table.")
    meta = dict(table.metadata)
    mode = AssessmentMode(meta["assessment_mode"])
    shields = json.loads(meta["requested_shields_g_cm2"])
    expected = {(shield, req.item): req for shield in shields for req in _REQUIREMENTS}
    keys = [col.key for col in table.columns]
    for row in table.rows:
        cells = dict(zip(keys, row.cells, strict=True))
        item = cells["item"]
        shield = cells["thickness_g_cm2"]
        if type(item) is not int or type(shield) not in (int, float):
            return True
        req = expected.pop((shield, item), None)
        if req is None or cells["product"] != req.product or cells["mode"] != mode.value:
            return True
        is_envelope = mode is AssessmentMode.PEAK and "+" in req.source
        if (
            cells["blocks_required"] is not False
            or not is_envelope
            and cells["status"] != "available"
        ):
            return True
    return bool(expected)
