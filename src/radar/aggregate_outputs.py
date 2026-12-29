"""User-facing multi-source spectra: report-only, never new dose/SEE inputs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from math import fsum

from radar.core.aggregate_spectral_bins import sum_shielded_spectral_bins
from radar.core.products import SpectrumProduct, product_kinds_for_assessment_mode
from radar.core.project import CalculationConfig
from radar.core.types import (
    AssessmentMode,
    LetSpectrumRole,
    Particle,
    RadiationSource,
    SpectrumCompleteness,
)
from radar.core.units import Unit
from radar.erb.shielding import ERB_PROTON_AL_SHIELDING_MODEL
from radar.gcr.shielding import GCR_PROTON_AL_SHIELDING_MODEL
from radar.output_tables import (
    OutputTable,
    OutputTableColumn,
    OutputTableKind,
    output_table_from_rows,
)
from radar.pipelines.dose import (
    let_products_by_thickness_from_pipeline_results,
    shielded_products_by_thickness_from_pipeline_results,
)
from radar.pipelines.erb import ErbPipelineResult
from radar.pipelines.gcr import GcrPipelineResult
from radar.pipelines.sep import SepPipelineResult
from radar.shielding.sep_proton import SEP_PROTON_AL_SHIELDING_MODEL

_TOTAL_PROTON_MODEL = {
    RadiationSource.SEP: SEP_PROTON_AL_SHIELDING_MODEL,
    RadiationSource.GCR: GCR_PROTON_AL_SHIELDING_MODEL,
    RadiationSource.ERB: ERB_PROTON_AL_SHIELDING_MODEL,
}


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _hze_roster_reasons(
    pipeline: SepPipelineResult | GcrPipelineResult | None,
    thickness: float,
    mode: AssessmentMode,
) -> tuple[str, ...]:
    """Some legacy omissions live on the shielding stage, not on its surviving sum."""
    if pipeline is None:
        return ()
    kinds = product_kinds_for_assessment_mode(mode)
    reasons: list[str] = []
    for stage in pipeline.shielding_let_by_thickness:
        if stage.thickness_g_cm2 != thickness:
            continue
        native = stage.hze_transport_result
        if native is not None:
            reasons.extend(native.incomplete_reasons)
            continue
        for kind, mapped in stage.let_results_by_kind.items():
            if kind not in kinds:
                continue
            expected = {
                p.spectrum.species.atomic_number
                for p in pipeline.on_orbit_products
                if p.kind is kind
                and p.spectrum.particle is Particle.HZE
                and p.spectrum.species is not None
                and p.spectrum.species.atomic_number is not None
            }
            missing = sorted(expected.difference(mapped.hze_let_by_z))
            if missing:
                reasons.append("missing transported HZE LET for Z=" + ",".join(map(str, missing)))
    return tuple(dict.fromkeys(reasons))


def aggregate_output_table(
    *,
    products: Sequence[SpectrumProduct],
    mode: AssessmentMode,
    thickness: float,
    hze: bool,
    roster_reasons: Sequence[str] = (),
) -> OutputTable:
    """Report known contributions and their support without extrapolating."""
    peak = mode is AssessmentMode.PEAK
    particle = Particle.HZE if hze else Particle.PROTON
    required = (
        (RadiationSource.SEP, RadiationSource.GCR)
        if hze
        else (
            RadiationSource.SEP,
            RadiationSource.GCR,
            RadiationSource.ERB,
        )
    )
    kinds = product_kinds_for_assessment_mode(mode)
    candidates = [
        p
        for p in products
        if p.kind in kinds
        and p.spectrum.particle is particle
        and (
            (not hze and _TOTAL_PROTON_MODEL[p.spectrum.source] in p.spectrum.model.split("+"))
            or (
                p.spectrum.let_role is LetSpectrumRole.HZE_DIRECT_ION
                and p.spectrum.species is not None
                and p.spectrum.species.is_aggregate
            )
        )
    ]
    spectra = [p.spectrum for p in candidates]
    key = "all_hze_let" if hze else "all_proton_energy"
    x_unit = Unit.LET if hze else Unit.MEV
    y_unit = (
        (Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE)
        if hze
        else (Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE)
    )
    name = "ЛПЭ ТЗЧ СКЛ + ГКЛ в Si" if hze else "Протоны СКЛ + ГКЛ + ЕРПЗ"
    temporal = "sum_of_source_peak_envelopes" if peak else "mission_fluence_sum"
    ordinate = (
        "Сумма пиков источников (не одновременный максимум)" if peak else "Суммарный флюенс за САС"
    )
    meta = {
        "required_product": key,
        "assessment_mode": mode.value,
        "shielding_areal_density_g_cm2": format(thickness, ".17g"),
        "shielding_material": "Al",
        "location": "behind_shield",
        "source": "+".join(s.value for s in required),
        "particle": particle.value,
        "temporal_semantics": temporal,
        "coverage_policy": ("common_window_only_no_extrapolation" if hze
                            else "union_known_contributions_no_extrapolation"),
        "use": "report_only",
        "input_products": _json(
            [
                {
                    "source": s.source.value,
                    "kind": p.kind.value,
                    "model": s.model,
                    "version": s.model_reference.version if s.model_reference else None,
                    "datasets": s.model_reference.dataset_refs if s.model_reference else (),
                    "trace": [
                        (t.name, t.version, dict(t.parameters)) for t in s.transformation_chain
                    ],
                }
                for p, s in zip(candidates, spectra, strict=True)
            ]
        ),
    }
    if hze:
        meta.update(let_role=LetSpectrumRole.HZE_DIRECT_ION.value, let_target="Si")
    reasons = list(roster_reasons)
    for s in spectra:
        reasons.extend(f"{s.source.value}: {r}" for r in s.incomplete_reasons)
        if s.completeness is not SpectrumCompleteness.COMPLETE and not s.incomplete_reasons:
            reasons.append(f"{s.source.value}: input completeness not established")
    rows: tuple[dict[str, float], ...] = ()
    try:
        for src in required:
            n = sum(s.source is src for s in spectra)
            if n != 1:
                raise ValueError(f"{src.value}: expected one selected contribution, found {n}")
        if any(
            s.assessment_mode is not mode
            or s.shielding is None
            or s.shielding.areal_density_g_cm2 != thickness
            for s in spectra
        ):
            raise ValueError("Selected input does not match the requested mode/shield.")
        total = sum_shielded_spectral_bins(spectra)
    except ValueError as exc:
        reasons.append(str(exc))
    else:
        if total.support_truncated:
            reasons.append("source domains differ; sum outside their intersection is unknown")
        if not hze:
            intervals = total.coverage_intervals
            meta["integral_on_union"] = str(total.integral)
            meta["coverage_intervals_mev"] = _json([
                {"lower": a, "upper": b, "sources": sources}
                for a, b, sources in intervals
            ])
            if any(len(sources) < len(required) for _, _, sources in intervals):
                ordinate += " (сумма известных вкладов)"
                reasons.append(
                    "Диапазоны энергий различаются: вне общей области учтены только "
                    "доступные источники, остальные вклады неизвестны."
                )
        if hze or max(r.lower for r in total.input_integrals) < min(r.upper for r in total.input_integrals):
            meta["integral_on_common_window"] = str(
                total.integral if hze else fsum(r.common_integral for r in total.input_integrals)
            )
        rows = tuple({"x": x, "value": y} for x, y in zip(total.x, total.y, strict=True))
        meta.update(
            bin_edges=_json(total.bin_edges),
            ordinate_basis="bin_average",
            angular_basis="omnidirectional_4pi",
            input_integrals=_json(
                [
                    {
                        "source": r.source.value,
                        "lower": r.lower,
                        "upper": r.upper,
                        "full": r.full_integral,
                        "common": r.common_integral,
                    }
                    for r in total.input_integrals
                ]
            ),
            coalesced_edge_count=str(total.coalesced_edge_count),
        )
        if spectra[0].mission_duration_s is not None:
            meta["mission_duration_s"] = str(spectra[0].mission_duration_s)
    meta.update(
        completeness="incomplete" if reasons else "complete",
        incomplete_reasons=_json(list(dict.fromkeys(reasons))),
    )
    return output_table_from_rows(
        table_id=f"{key}_{mode.value}_t{thickness!r}",
        title=f"{name}, Al {thickness:g} г/см² — {ordinate}",
        kind=OutputTableKind.SPECTRUM,
        columns=(
            OutputTableColumn("x", "ЛПЭ" if hze else "Энергия", x_unit.value),
            OutputTableColumn("value", ordinate, y_unit.value),
        ),
        rows=rows,
        metadata=meta,
    )


def aggregate_spectral_output_tables(
    config: CalculationConfig,
    *,
    sep: SepPipelineResult | None,
    gcr: GcrPipelineResult | None,
    erb: ErbPipelineResult | None,
) -> tuple[OutputTable, ...]:
    energy = shielded_products_by_thickness_from_pipeline_results(
        sep_result=sep,
        gcr_result=gcr,
        erb_result=erb,
    )
    let = let_products_by_thickness_from_pipeline_results(sep_result=sep, gcr_result=gcr)
    tables: list[OutputTable] = []
    for thickness in config.shielding.thicknesses_g_cm2:
        roster = tuple(
            f"{src}: {r}"
            for src, pipe in (("sep", sep), ("gcr", gcr))
            for r in _hze_roster_reasons(pipe, thickness, config.assessment_mode)
        )
        tables.extend(
            (
                aggregate_output_table(
                    products=energy.get(thickness, ()),
                    mode=config.assessment_mode,
                    thickness=thickness,
                    hze=False,
                ),
                aggregate_output_table(
                    products=let.get(thickness, ()),
                    mode=config.assessment_mode,
                    thickness=thickness,
                    hze=True,
                    roster_reasons=roster,
                ),
            )
        )
    return tuple(tables)
