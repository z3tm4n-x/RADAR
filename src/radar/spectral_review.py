"""Engineering review of recorded spectra, separate from the immutable §6 receipt."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import fsum, isclose, isfinite
from typing import Mapping

from radar.output_tables import OutputTable
from radar.project_file import ProjectFile
from radar.spectral_balance import _curve, number
from radar.spectral_coverage import COVERAGE_TABLE_ID, _REQUIREMENTS, _contract_issues


@dataclass(frozen=True)
class SpectrumReview:
    item: int
    depth: float
    product: str
    role: str
    table_id: str | None
    status: str  # Original producer/receipt status, including INCOMPLETE.
    check: str  # Output contract, not independent validation of a physics model.
    coverage: str
    coverage_note: str
    reason: str
    zero: bool | None
    sampled: bool
    release_allowed: bool

    @property
    def detail(self) -> str:
        if not self.sampled:
            return self.coverage_note
        return "; ".join(filter(None, (self.coverage_note, _SAMPLED)))


@dataclass(frozen=True)
class _Support:
    level: str
    note: str = ""


_INPUTS = {9: (6, 7, 8), 13: (6,), 14: (7,), 15: (8,), 16: (11, 12)}
_UNKNOWN = _Support("unknown", "недостаточно сведений о покрытии")
_SAMPLED = "IRENE: выборка витков, допуск 10% не подтверждён этой проверкой"


def _integral(value: object) -> float:
    x = number(value)
    if x < 0:
        raise ValueError("отрицательный интеграл в балансе")
    return x


def _ions(table: OutputTable, tables: Mapping[str, OutputTable], source: str) -> _Support:
    """Account for each expected Z once. Only the producer can establish a model zero."""
    ledger = tables.get(table.table_id.rsplit("_let_", 1)[0] + "_support_ledger")
    if ledger is None:
        return _UNKNOWN
    keys = [c.key for c in ledger.columns]
    expected = {2, *range(6, 29)} if source == "sep" else set(range(2, 93))
    tails = ("outside_al_domain_integral", "below_output_window_integral",
             "above_output_window_integral", "outside_si_domain_integral",
             "below_let_window_integral", "above_let_window_integral")
    zeros = 0
    residual = False
    for row in ledger.rows:
        fields = dict(zip(keys, row.cells, strict=True))
        z = fields.get("z")
        if type(z) is not int or z not in expected:
            return _Support("unknown", "повтор или неверный Z в балансе ТЗЧ")
        expected.remove(z)
        case = fields.get("input_case")
        if case == "model_zero" and source == "gcr" and z in (84, 85, 86, 87, 88, 89, 91):
            if "source_integral" in fields and _integral(fields["source_integral"]):
                raise ValueError(f"ненулевой вход Z={z} отмечен как модельный ноль")
            zeros += 1
            continue
        if case == "missing_pair":
            return _Support("partial", f"нет пары таблиц Al/Si для Z={z}")
        if case != "transported":
            return _UNKNOWN
        if any(_integral(fields[k]) != 0 for k in tails):
            return _Support("partial", f"вклад Z={z} за пределами таблиц или сетки")
        residual |= _integral(fields["unresolved_low_residual_integral"]) > 0
    if expected:
        return _Support("partial", f"нет баланса для Z={min(expected)}")
    notes = []
    if zeros:
        notes.append(f"модельных нулей: {zeros}")
    if residual:
        notes.append("остаток ниже нижней границы пробега")
    return _Support("bounded" if residual else "covered", "; ".join(notes))


def _parameters(meta: dict[str, str]) -> dict[str, str]:
    chain = json.loads(meta.get("transformation_chain", "[]"))
    params: dict[str, str] = {}
    if not isinstance(chain, list):
        raise ValueError("invalid transformation chain")
    for step in chain:
        if not isinstance(step, dict) or not isinstance(step.get("parameters"), dict):
            raise ValueError("invalid transformation step")
        params.update(step["parameters"])
    return params


def _transport(meta: dict[str, str], item: int) -> _Support:
    # Check the numerical ledger even if the upstream orbit/map is incomplete.
    params = _parameters(meta)
    parts = []
    if "csda_input" in params:
        parts = [float(params["csda_" + k]) for k in (
            "outside_table", "stopped", "below_range_floor", "below_window", "in_window", "above_window",
        )]
        if (any(not isfinite(v) or v < 0 for v in parts)
                or not isclose(fsum(parts), float(params["csda_input"]), rel_tol=1e-10)):
            raise ValueError("нарушен баланс переноса через Al")
    if item in (8, 10):
        trace = meta.get("radbelt_trace_support")
        maps = meta.get("radbelt_map_support")
        appendix = meta.get("appendix_e_support")
        if "unavailable" in (trace, maps, appendix):
            return _Support("unavailable", "нет применимых данных ЕРПЗ")
        if ("partial_contribution" in (trace, appendix) or maps == "limited"
                or "radbelt_unavailable_bins_zero_based" in meta):
            return _Support("partial", "неполное покрытие трассы или карт ЕРПЗ")
        if "irene_window" in meta:
            if meta["irene_window"] not in ("full_mission", "representative_turns"):
                return _Support("partial", "обзор не покрывает миссию")
            valid = int(meta["irene_flux_samples"])
            total = int(meta["irene_total_samples"])
            if not 0 <= valid <= total or total <= 0:
                return _UNKNOWN
            if valid != total:
                return _Support("partial" if valid else "unavailable", "не все точки IRENE доступны")
        elif (trace, maps) != ("covered", "regular"):
            return _UNKNOWN
    if not parts:
        return _UNKNOWN
    if parts[0] or parts[3] or parts[5]:
        return _Support("partial", "часть входа вне таблиц или выходной сетки")
    if item != 10 and _integral(float(params["mt3_unknown_csda_upper"])) != 0:
        return _Support("bounded", "часть переноса ограничена областью данных модели")
    if parts[2]:
        return _Support("bounded", "остаток ниже нижней границы пробега")
    return _Support("covered")


def _coverage(
    item: int, table: OutputTable, tables: Mapping[str, OutputTable],
    prior: dict[int, SpectrumReview],
) -> _Support:
    meta = dict(table.metadata)
    if item in (11, 12):
        return _ions(table, tables, meta["source"])
    if item not in _INPUTS:
        return _transport(meta, item)
    inputs = [prior[i] for i in _INPUTS[item]]
    if any(p.check != "checked" for p in inputs):
        raise ValueError("не подтверждён вход зависимого спектра")
    for p in inputs:
        if p.coverage == "unavailable":
            level = "unavailable" if len(inputs) == 1 else "partial"
            return _Support(level, f"вход №{p.item}: {p.coverage_note}")
    if item in (13, 14, 15):
        if _integral(float(meta["omitted_energy_integral"])) != 0:
            return _Support("partial", "часть энергий не перенесена в ЛПЭ")
    else:
        axes = [json.loads(dict(tables[str(p.table_id)].metadata)["bin_edges"]) for p in inputs]
        if len({(axis[0], axis[-1]) for axis in axes}) != 1:
            return _Support("partial", "диапазоны источников различны; сумма только известных вкладов")
    for level in ("partial", "unknown", "bounded"):
        for p in inputs:
            if p.coverage == level:
                return _Support(level, f"вход №{p.item}: {p.coverage_note}")
    return _Support("covered")


def review_spectra(project: ProjectFile) -> tuple[SpectrumReview, ...]:
    """Read the verified project's §6 receipt. Never promote its original status.

    ProjectFile has already checked table IDs, the receipt and numerical sums.
    No subjective classification by matching text in incomplete_reasons.
    """
    result = project.calculation_result
    if result is None:
        return ()
    tables = {t.table_id: t for t in result.output_tables}
    receipt = tables.get(COVERAGE_TABLE_ID)
    if receipt is None:
        return ()
    keys = [c.key for c in receipt.columns]
    out: list[SpectrumReview] = []
    by_depth: dict[float, dict[int, SpectrumReview]] = {}
    requirements = {r.item: r for r in _REQUIREMENTS}
    for row in receipt.rows:
        fields = dict(zip(keys, row.cells, strict=True))
        item = int(number(fields["item"]))
        depth = number(fields["thickness_g_cm2"])
        prior = by_depth.setdefault(depth, {})
        req = requirements[item]
        status = str(fields["status"])
        table_id = str(fields["table_id"]) if fields["table_id"] else None
        check = status
        support = _Support("not_requested" if status == "not_requested" else "unavailable")
        zero: bool | None = None
        sampled = any(prior[i].sampled for i in _INPUTS.get(item, ()))
        if status in ("available", "incomplete") and table_id:
            table = tables[table_id]
            meta = dict(table.metadata)
            sampled |= meta.get("irene_window") == "representative_turns"
            issues = _contract_issues(req, table, meta, result.config.assessment_mode)
            try:
                if issues:
                    raise ValueError("; ".join(issues))
                axis = "linear_energy_transfer" if item >= 11 else "kinetic_energy"
                if meta.get("axis_kind", axis) != axis:
                    raise ValueError("ось не соответствует виду спектра")
                if item >= 11 and meta.get("let_target", "Si") != "Si":
                    raise ValueError("ЛПЭ не в кремнии")
                if meta.get("shield_geometry", "centered_spherical_shell") != "centered_spherical_shell":
                    raise ValueError("неверная геометрия защиты")
                if (meta.get("angular_basis") != "omnidirectional_4pi"
                        or meta.get("ordinate_basis") != "bin_average"):
                    raise ValueError("не подтверждена нормировка 4π или средняя плотность по каналу")
                edges, values = _curve(table)
                if edges[0] < 0:
                    raise ValueError("отрицательная граница сетки")
                zero = not any(values)
                check = "checked"
                support = _coverage(item, table, tables, prior)
            except KeyError:
                support = _UNKNOWN  # Older records may lack coverage diagnostics.
            except (TypeError, ValueError, OverflowError) as exc:
                check = "invalid"
                support = _Support("unknown", str(exc))
        review = SpectrumReview(
            item, depth, req.product, str(fields["role"]), table_id, status, check,
            support.level, support.note, str(fields["reason"] or ""), zero, sampled,
            result.is_release_ready() and status == "available" and check == "checked"
            and support.level == "covered" and fields["role"] == "assessment",
        )
        prior[item] = review
        out.append(review)
    return tuple(out)
