"""Opt-in fixed-panel integration of original proton point sources.

The source-independent response reuses the existing MF3/MF6, attenuation
and exit operators. Its optional bin-local schedule resolves each original
output bin's own depth crossings without adding coupled outer-source nodes.
It remains a diagnostic: neither a fixed GL4 rule nor its panel count proves
convergence, resolves an incomplete depth partition, or supplies missing data.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import json
from math import fsum, inf, isfinite, nextafter
from numbers import Real
from typing import Any, Literal

from radar.core.spectra import ShieldingDescriptor, Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum, mark_spectrum_incomplete
from radar.core.types import (
    Particle, RadiationSource, SpectrumLocation, SpectrumOrdinateBasis, SpectrumQuantity,
)
from radar.core.units import Unit
from radar.nuclear.tendl import assess_tendl_incident_energy_coverage
from radar.shielding.proton_al import (
    ProtonAlRangeEnergyTable, resolve_proton_output_bin_edges,
)
from radar.shielding.proton_bin_depth import (
    calculate_bin_depth_response, prepare_bin_depth_plan,
)
from radar.shielding.proton_al_secondary import (
    PROTON_AL_SECONDARY_ACTIVE_PDF_SUPPORT_REASON,
    PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON,
    PROTON_AL_SECONDARY_ATTENUATION_MISSING_REASON,
    PROTON_AL_SECONDARY_ATTENUATION_OPERATOR,
    PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON,
    PROTON_AL_SECONDARY_DEPTH_CROSSING_QUADRATURE_REASON,
    PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
    PROTON_AL_SECONDARY_PARTITION_BUDGET_REASON,
    PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
    PROTON_AL_SECONDARY_SCREENED_DOMAIN_REASON,
    PROTON_AL_SECONDARY_SUPPORT_OPERATOR,
    PROTON_AL_SECONDARY_TRANSPORT_DOMAIN_REASON_PREFIX,
    DepthCrossingQuadrature, SecondaryProtonKernel,
    _GAUSS_LEGENDRE_4_NODES, _GAUSS_LEGENDRE_4_WEIGHTS,
    _SingleIncidentResponse,
    _active_cell_incident_energy_knots,
    _build_nonelastic_optical_depth_table,
    _exit_depth_partition_parameters,
    _point_source_quadrature_boundaries,
    _prepare_exit_depth_partition,
    _single_incident_secondary_response,
    calculate_secondary_proton_spectrum_through_al,
)

PROTON_PANEL_MODEL = "proton_secondary_al_fixed_incident_panels"
PROTON_PANEL_QUADRATURE_UNQUALIFIED_REASON = (
    "secondary-proton fixed-panel incident-energy quadrature accuracy has not "
    "been established by refinement"
)
PROTON_PANEL_RESPONSE_RESOLUTION_REASON = (
    "secondary-proton fixed-panel response resolution is limited by binary64 "
    "coordinates on narrow panels; source weights are retained, but response "
    "accuracy on those panels is not qualified"
)
_DATA_REFS = (
    "stopping/proton_al_range.csv", "tendl/p_al27_mf3_xs.csv",
    "tendl/p_al27_mf6_proton_yield.csv", "tendl/p_al27_mf6_proton_pdf.csv",
)
_FLUX_QUANTITIES = (
    SpectrumQuantity.DIFFERENTIAL_FLUX, SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
    SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX, SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
)


@dataclass(frozen=True)
class IncidentPanelQuadrature:
    """Explicit fixed rule with separately bounded vector and scalar work.

    The historical depth schedule remains the default. Scalar-response and
    depth-sample limits apply only to the opt-in bin-local schedule. Scalar
    calls are preflighted for the whole invocation; depth work is checked for
    every complete next vector before any of its bins is evaluated. Exhaustion
    raises without returning a partial spectrum, not a shortened zero tail.
    """

    subdivisions: int = 1
    max_response_evaluations: int = 8192
    depth_partition_strategy: Literal["shared_legacy", "per_output_bin_active_cells"] = "shared_legacy"
    max_bin_response_evaluations: int = 1_000_000
    max_depth_samples: int = 100_000_000

    def __post_init__(self) -> None:
        if type(self.subdivisions) is not int or self.subdivisions not in (1, 2, 4):
            raise ValueError("Panel subdivisions must be one of 1, 2 or 4.")
        if type(self.max_response_evaluations) is not int or self.max_response_evaluations < 1:
            raise ValueError("The vector-response budget must be a positive integer.")
        if self.depth_partition_strategy not in ("shared_legacy", "per_output_bin_active_cells"):
            raise ValueError("Unknown panel depth-partition strategy.")
        if any(type(n) is not int or n < 1 for n in (
            self.max_bin_response_evaluations, self.max_depth_samples,
        )):
            raise ValueError("Scalar-response and depth-sample budgets must be positive integers.")


@dataclass(frozen=True)
class SecondaryPanelResult:
    spectra: tuple[Spectrum1D, ...]
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class _Panel:
    lower: float
    upper: float
    classification: str
    basis: str
    endpoints: tuple[tuple[float, float], ...]
    # (rounded response energy, dimensionless local fraction, dE weight)
    samples: tuple[tuple[float, float, float], ...]
    resolution_limited: bool


def _finite_sum(values: Any) -> float:
    try:
        result = fsum(values)
    except (OverflowError, ValueError) as error:
        raise ValueError("Panel integral is not representable as a finite float.") from error
    if not isfinite(result):
        raise ValueError("Panel integral must be finite.")
    return result


def _source_value(source: Spectrum1D, energy: float) -> float:
    """Evaluate the ORIGINAL piecewise-linear source, never extrapolate it."""
    if not source.x[0] <= energy <= source.x[-1]:
        raise ValueError("Panel source evaluation would extrapolate its point domain.")
    index = min(bisect_right(source.x, energy) - 1, len(source.x) - 2)
    lower, upper = source.x[index:index + 2]
    fraction = (energy - lower) / (upper - lower)
    return (1.0 - fraction) * source.y[index] + fraction * source.y[index + 1]


def _source_integral(source: Spectrum1D) -> float:
    return _finite_sum(
        (b-a) * (0.5*ya + 0.5*yb)
        for a, b, ya, yb in zip(source.x, source.x[1:], source.y, source.y[1:])
    )


def _validate_sources(sources: tuple[Spectrum1D, ...]) -> None:
    if not isinstance(sources, tuple) or not sources:
        raise ValueError("Panel integration requires a nonempty immutable source tuple.")
    domain = None
    for source in sources:
        if not isinstance(source, Spectrum1D):
            raise ValueError("Panel integration requires Spectrum1D sources.")
        if (source.particle is not Particle.PROTON
                or source.source not in (RadiationSource.SEP, RadiationSource.GCR, RadiationSource.ERB)
                or source.x_unit is not Unit.MEV
                or source.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE
                or len(source.x) < 2):
            raise ValueError("Panel integration requires proton point sources in MeV.")
        expected = (Unit.DIFFERENTIAL_FLUENCE
                    if source.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
                    else Unit.DIFFERENTIAL_FLUX if source.quantity in _FLUX_QUANTITIES else None)
        if expected is None or source.y_unit is not expected:
            raise ValueError("Point-source differential quantity and ordinate units disagree.")
        if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v <= 0
               for v in source.x):
            raise ValueError("Point-source energies must be finite and positive.")
        if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v < 0
               for v in source.y):
            raise ValueError("Point-source ordinates must be finite and nonnegative.")
        if domain is None:
            domain = (source.x[0], source.x[-1])
        if (source.x[0], source.x[-1]) != domain:
            raise ValueError("Batched point sources must have exactly the same endpoint domain.")


def _refined_intervals(
    boundaries: tuple[float, ...], subdivisions: int,
) -> tuple[tuple[tuple[float, float], ...], int]:
    intervals = tuple(zip(boundaries, boundaries[1:]))
    unsplittable: set[tuple[float, float]] = set()
    for _ in range({1: 0, 2: 1, 4: 2}[subdivisions]):
        refined = []
        for lower, upper in intervals:
            middle = lower + 0.5 * (upper-lower)
            if not lower < middle < upper:
                unsplittable.add((lower, upper))
                refined.append((lower, upper))
            else:
                refined.extend(((lower, middle), (middle, upper)))
        intervals = tuple(refined)
    return intervals, len(unsplittable)


def _outside_reaction_support_at_every_depth(
    lower: float, thickness: float, table: ProtonAlRangeEnergyTable, maximum: float,
) -> bool:
    """Strict conservative RANGE proof; an inverse-derived energy cap is not a cut."""
    conservative_range = nextafter(
        nextafter(table.range_at_energy(lower), -inf) - nextafter(thickness, inf), -inf,
    )
    energy = table.energy_at_range(max(table.range_g_cm2[0], conservative_range))
    return nextafter(energy, -inf) > nextafter(maximum, inf)


def _prepare_panels(
    sources: tuple[Spectrum1D, ...], boundaries: tuple[float, ...],
    table: ProtonAlRangeEnergyTable, kernel: SecondaryProtonKernel,
    thickness: float, options: IncidentPanelQuadrature,
) -> tuple[tuple[_Panel, ...], int]:
    support = kernel.incident_energy_support
    assert support is not None
    intervals, unsplittable = _refined_intervals(boundaries, options.subdivisions)
    panels = []
    for lower, upper in intervals:
        endpoints = tuple((_source_value(s, lower), _source_value(s, upper)) for s in sources)
        if all(a == b == 0.0 for a, b in endpoints):
            classification, basis = "source_zero", "zero_linear_source_in_all_batch_members"
        elif lower < table.energy_mev[0] or upper > table.energy_mev[-1]:
            classification, basis = "omitted_unsupported", "incident_range_domain"
        elif _outside_reaction_support_at_every_depth(lower, thickness, table, support.maximum_mev):
            classification, basis = "omitted_unsupported", "all_primary_depths_outside_tendl_support"
        else:
            classification, basis = "evaluate", "retained_full_or_partial_reaction_path"
        samples = tuple(
            (lower + (0.5 * (1.0 + node)) * (upper-lower),
             0.5 * (1.0 + node), 0.5 * weight * (upper-lower))
            for node, weight in zip(_GAUSS_LEGENDRE_4_NODES, _GAUSS_LEGENDRE_4_WEIGHTS, strict=True)
        ) if classification == "evaluate" else ()
        if any(not lower <= energy <= upper for energy, _, _ in samples):
            raise ValueError("Rounded response coordinate escaped its source panel.")
        limited = bool(samples) and (
            len({energy for energy, _, _ in samples}) < 4
            or any(not lower < energy < upper for energy, _, _ in samples)
        )
        panels.append(_Panel(lower, upper, classification, basis, endpoints, samples, limited))
    return tuple(panels), unsplittable


def _add_compensated(totals: list[float], corrections: list[float], index: int, value: float) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError("A panel contribution must be finite and nonnegative.")
    old = totals[index]
    new = old + value
    if not isfinite(new):
        raise ValueError("The accumulated panel integral is not finite.")
    corrections[index] += ((old-new)+value if old >= value else (value-new)+old)
    totals[index] = new


def calculate_secondary_panel_spectra(
    *, sources: tuple[Spectrum1D, ...], stopping_table: ProtonAlRangeEnergyTable,
    kernel: SecondaryProtonKernel, thickness_g_cm2: float,
    output_energy_centers_mev: tuple[float, ...],
    output_bin_edges_mev: tuple[float, ...] | None = None,
    options: IncidentPanelQuadrature = IncidentPanelQuadrature(),
    depth_steps: int = 24, survival_integration_steps: int = 64,
    depth_quadrature: DepthCrossingQuadrature = DepthCrossingQuadrature(),
) -> SecondaryPanelResult:
    """Integrate each original linear source against one locally cached K(E).

    All sources keep their own amplitudes/mode; only response vectors are
    shared. Known incident knots and their full-depth range images split the
    source support, including the partially supported entrance strip ABOVE
    the nominal TENDL maximum. The opt-in bin-local schedule retains each bin's
    reachable depth crossings, with explicit budget fallback and PDF support
    warnings. Neither schedule alone proves convergence. The complete vector
    and (when applicable) scalar call counts are checked before any response.
    """
    _validate_sources(sources)
    if not isinstance(options, IncidentPanelQuadrature):
        raise ValueError("Explicit IncidentPanelQuadrature options are required.")
    if not isinstance(depth_quadrature, DepthCrossingQuadrature):
        raise ValueError("Explicit DepthCrossingQuadrature options are required.")
    if (isinstance(thickness_g_cm2, bool) or not isinstance(thickness_g_cm2, Real)
            or not isfinite(thickness_g_cm2) or thickness_g_cm2 < 0):
        raise ValueError("Shield thickness must be finite and nonnegative.")
    if any(type(n) is not int or n < 1 for n in (depth_steps, survival_integration_steps)):
        raise ValueError("Depth and survival integration steps must be positive integers.")
    if output_energy_centers_mev is None:
        raise ValueError("An explicit output-centre grid is required.")
    output_edges = resolve_proton_output_bin_edges(output_energy_centers_mev, output_bin_edges_mev)
    assert output_edges is not None
    qualification = {
        "source_grid_remapped": False, "implicit_time_factor_applied": False,
        "physical_accuracy_verified": False, "incident_quadrature_convergence_verified": False,
        "secondary_quadrature_convergence_verified": False, "normative_export_allowed": False,
        "full_result_error_bound_available": False,
    }
    if thickness_g_cm2 == 0.0:
        spectra = tuple(calculate_secondary_proton_spectrum_through_al(
            incident_spectrum=source, stopping_table=stopping_table, kernel=kernel,
            thickness_g_cm2=0.0, depth_steps=depth_steps,
            survival_integration_steps=survival_integration_steps,
            output_energy_centers_mev=output_energy_centers_mev,
            output_bin_edges_mev=output_bin_edges_mev,
        ) for source in sources)
        return SecondaryPanelResult(spectra, {
            **qualification, "status": "zero_shield_identity", "response_evaluations": 0,
            "planned_response_evaluations": 0, "panel_count": 0,
            "unresolved_response_resolution_panels": 0, "omitted_unsupported_intervals": 0,
            "source_integrals_by_source": [],
        })
    if not kernel.products:
        raise ValueError("Positive-shield panel integration requires a populated production kernel.")
    support = kernel.incident_energy_support
    assert support is not None
    original_union = tuple(sorted({energy for source in sources for energy in source.x}))
    incident_knots = _active_cell_incident_energy_knots(kernel=kernel, stopping_table=stopping_table)
    boundaries = _point_source_quadrature_boundaries(
        source_nodes=original_union, incident_energy_knots=incident_knots,
        stopping_table=stopping_table, thickness_g_cm2=thickness_g_cm2,
    )
    panels, unsplittable = _prepare_panels(
        sources, boundaries, stopping_table, kernel, thickness_g_cm2, options,
    )
    needed = {energy for panel in panels for energy, _, _ in panel.samples}
    if len(needed) > options.max_response_evaluations:
        raise ValueError(
            f"Panel response preflight needs {len(needed)} vector evaluations, "
            f"exceeding the budget {options.max_response_evaluations}; no responses evaluated."
        )
    bin_local = options.depth_partition_strategy == "per_output_bin_active_cells"
    planned_scalar = len(needed) * len(output_energy_centers_mev) if bin_local else 0
    if planned_scalar > options.max_bin_response_evaluations:
        raise ValueError(
            f"Panel scalar-response preflight needs {planned_scalar} evaluations, exceeding "
            f"the budget {options.max_bin_response_evaluations}; no responses evaluated."
        )
    # The default uses exactly the old shared depth policy. The opt-in path
    # prepares only each fixed-E bin's depth geometry, never outer source knots.
    depth = None if bin_local else _prepare_exit_depth_partition(
        output_edges_mev=output_edges, thickness_g_cm2=thickness_g_cm2,
        stopping_table=stopping_table, kernel=kernel, options=depth_quadrature,
    )
    cross_section = kernel.nonelastic_cross_section
    optical_depth = (None if cross_section is None or bin_local else _build_nonelastic_optical_depth_table(
        stopping_table=stopping_table, cross_section_table=cross_section,
    ))
    scalar_calls = depth_samples = fallback_bins = crossing_records = max_crossings = 0
    pdf_support_missing = False
    cache: dict[float, _SingleIncidentResponse] = {}
    totals = [[0.0] * len(output_energy_centers_mev) for _ in sources]
    corrections = [[0.0] * len(output_energy_centers_mev) for _ in sources]
    for panel in panels:
        for energy, fraction, weight in panel.samples:
            if energy not in cache:
                if len(cache) >= options.max_response_evaluations:
                    raise ValueError("Panel vector-response budget exhausted; no partial result returned.")
                if bin_local:
                    # Check the ENTIRE next vector's work before its first K.
                    # No arbitrary prefix, missing bin, or UNKNOWN becomes zero.
                    plan = prepare_bin_depth_plan(
                        entrance_energy_mev=energy, output_centers_mev=output_energy_centers_mev,
                        output_edges_mev=output_edges, thickness_g_cm2=thickness_g_cm2,
                        stopping_table=stopping_table, kernel=kernel, incident_energy_knots=incident_knots,
                        depth_steps=depth_steps, depth_options=depth_quadrature,
                        max_scalar_response_evaluations=options.max_bin_response_evaluations-scalar_calls,
                        max_depth_samples=options.max_depth_samples-depth_samples,
                    )
                    response = calculate_bin_depth_response(
                        plan, survival_integration_steps=survival_integration_steps,
                    )
                    scalar_calls += plan.scalar_response_count
                    depth_samples += plan.total_gl4_samples
                    fallback_bins += plan.budget_exceeded_count
                    crossing_records += plan.sum_crossing_records
                    max_crossings = max(max_crossings, plan.max_unique_crossings)
                    pdf_support_missing |= plan.pdf_support_missing
                else:
                    assert depth is not None
                    response = _single_incident_secondary_response(
                        entrance_energy_mev=energy, output_centers_mev=output_energy_centers_mev,
                        output_edges_mev=output_edges, thickness_g_cm2=thickness_g_cm2,
                        depth_steps=depth_steps, survival_integration_steps=survival_integration_steps,
                        stopping_table=stopping_table, kernel=kernel, optical_depth_table=optical_depth,
                        incident_energy_knots=incident_knots, exit_depth_knots_g_cm2=depth.knots_g_cm2,
                        reuse_birth_survival_partition=True,
                    )
                if (len(response.counts) != len(output_energy_centers_mev)
                        or any(not isfinite(y) or y < 0 for y in response.counts)):
                    raise ValueError("Invalid source-independent response vector.")
                cache[energy] = response
            for source_index, (left, right) in enumerate(panel.endpoints):
                # Source amplitude is evaluated in NORMALIZED panel coordinates.
                # Rounded E may equal an endpoint on an adjacent-float guard;
                # evaluating F(rounded E) would lose the linear source moment.
                source_weight = weight * ((1.0-fraction)*left + fraction*right)
                for bin_index, response_count in enumerate(cache[energy].counts):
                    _add_compensated(totals[source_index], corrections[source_index],
                                     bin_index, source_weight * response_count)
    if set(cache) != needed:
        raise RuntimeError("Observed response cache differs from the complete preflight plan.")
    omitted = tuple(panel for panel in panels if panel.classification == "omitted_unsupported")
    limited = sum(panel.resolution_limited for panel in panels)
    source_records = []
    for index, source in enumerate(sources):
        by_class = {
            category: _finite_sum((p.upper-p.lower) * (0.5*p.endpoints[index][0]+0.5*p.endpoints[index][1])
                                 for p in panels if p.classification == category)
            for category in ("evaluate", "omitted_unsupported", "source_zero")
        }
        source_records.append({
            "source_index": index, "source_node_count": len(source.x),
            "assessment_mode": source.assessment_mode.value if source.assessment_mode else None,
            "total_point_source_integral": _source_integral(source),
            "evaluated_point_source_integral": by_class["evaluate"],
            "omitted_unknown_point_source_integral": by_class["omitted_unsupported"],
            "source_zero_point_source_integral": by_class["source_zero"],
            "partition_point_source_integral": _finite_sum(by_class.values()),
            "integral_dimension": f"({source.y_unit.value}) * (MeV)",
            "source_weight_is_not_missing_output_bound": True,
        })
    common_reasons = [
        PROTON_PANEL_QUADRATURE_UNQUALIFIED_REASON, PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
        PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON, PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
        PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON,
    ]
    if limited:
        common_reasons.append(PROTON_PANEL_RESPONSE_RESOLUTION_REASON)
    depth_budget_exceeded = bool(fallback_bins or (depth is not None and depth.budget_exceeded))
    if depth_budget_exceeded:
        common_reasons.extend((PROTON_AL_SECONDARY_DEPTH_CROSSING_QUADRATURE_REASON,
                               PROTON_AL_SECONDARY_PARTITION_BUDGET_REASON))
    if pdf_support_missing:
        common_reasons.append(PROTON_AL_SECONDARY_ACTIVE_PDF_SUPPORT_REASON)
    if omitted:
        common_reasons.append(PROTON_AL_SECONDARY_SCREENED_DOMAIN_REASON)
    relevant = tuple(energy for p in panels if p.classification != "source_zero"
                     for energy in (p.lower, p.upper))
    responses = tuple(cache.values())
    reaction_reason = assess_tendl_incident_energy_coverage(
        relevant_energies_mev=(*relevant, *(e for r in responses for e in r.reaction_energies)),
        support=support,
    ).incomplete_reason(operator=PROTON_AL_SECONDARY_SUPPORT_OPERATOR)
    if reaction_reason is not None:
        common_reasons.append(reaction_reason)
    if cross_section is None:
        if any(r.attenuation_missing for r in responses):
            common_reasons.append(PROTON_AL_SECONDARY_ATTENUATION_MISSING_REASON)
    else:
        attenuation_support = cross_section.incident_energy_support
        assert attenuation_support is not None
        attenuation_reason = assess_tendl_incident_energy_coverage(
            relevant_energies_mev=(*relevant, *(e for r in responses for e in r.attenuation_energies)),
            support=attenuation_support,
        ).incomplete_reason(operator=PROTON_AL_SECONDARY_ATTENUATION_OPERATOR)
        if attenuation_reason is not None:
            common_reasons.append(attenuation_reason)
    range_missing = (
        any(p.basis == "incident_range_domain" for p in omitted)
        or any(r.stopped_below_range_support or r.range_domain_mappings for r in responses)
        or (any(a < stopping_table.energy_mev[0] or b > stopping_table.energy_mev[-1]
                for a, b in zip(output_edges, output_edges[1:]))
            and any(r.production_samples for r in responses))
    )
    if range_missing:
        common_reasons.append(
            f"{PROTON_AL_SECONDARY_TRANSPORT_DOMAIN_REASON_PREFIX}: the retained panel "
            "calculation has unsupported incident, depth or output/birth mappings; "
            "their omitted physical contribution is unknown"
        )
    diagnostics: dict[str, Any] = {
        **qualification, "status": "INCOMPLETE", "subdivisions": options.subdivisions,
        "source_count": len(sources), "common_source_node_count": len(original_union),
        "common_base_partition_node_count": len(boundaries), "panel_count": len(panels),
        "planned_response_evaluations": len(needed), "response_evaluations": len(cache),
        "max_response_evaluations": options.max_response_evaluations,
        "response_evaluation_unit": "vector_exit_spectrum_response",
        "response_cache_scope": "one_invocation_fixed_tables_shield_output_and_depth_policy",
        "response_bin_evaluations": len(cache) * len(output_energy_centers_mev),
        "depth_partition_strategy": options.depth_partition_strategy,
        "planned_scalar_bin_response_evaluations": planned_scalar,
        "scalar_bin_response_evaluations": scalar_calls,
        "primitive_response_evaluations": scalar_calls if bin_local else len(cache),
        "primitive_response_unit": "scalar_original_output_bin" if bin_local else "vector_exit_spectrum",
        "max_bin_response_evaluations": options.max_bin_response_evaluations,
        "bin_depth_gl4_samples": depth_samples if bin_local else None,
        "max_depth_samples": options.max_depth_samples,
        "depth_work_budget_policy": (
            "entire_next_vector_preflight_no_partial_result" if bin_local
            else "not_applied_shared_legacy"
        ),
        "depth_fallback_bin_response_count": fallback_bins,
        "depth_active_pdf_support_missing": pdf_support_missing,
        "depth_crossing_records_sum_across_energy_bins": crossing_records if bin_local else None,
        "depth_max_unique_crossings_per_energy_bin": max_crossings if bin_local else None,
        "production_sample_counter_unit": "scalar_bin_depth_sample" if bin_local else "vector_depth_sample",
        "coupled_outer_source_nodes_added": False,
        "unresolved_response_resolution_panels": limited,
        "unsplittable_requested_refinement_panels": unsplittable,
        "omitted_unsupported_intervals": len(omitted),
        "source_integrals_by_source": source_records,
        "source_domain_mev": (original_union[0], original_union[-1]),
        "depth_partition_budget_exceeded": depth_budget_exceeded,
        "depth_output_crossing_count": len(depth.knots_g_cm2) if depth is not None else None,
        "panel_records": tuple({"lower_mev": p.lower, "upper_mev": p.upper,
                                "classification": p.classification, "basis": p.basis,
                                "response_resolution_limited": p.resolution_limited} for p in panels),
        "omission_policy": "unknown_not_zero_no_missing_output_bound",
        "whole_source_nodes_retained_in_partition": set(original_union) <= set(boundaries),
        "common_incomplete_reasons": tuple(common_reasons),
    }
    depth_parameters = (_exit_depth_partition_parameters(depth, depth_quadrature)
                        if depth is not None else (
        ("depth_output_crossing_knots", "per_original_bin_active_cells_with_explicit_fallback"),
        ("depth_output_crossing_accuracy", "not_established_by_refinement"),
        ("depth_output_crossing_max_knots", str(depth_quadrature.max_depth_knots)),
        ("depth_active_max_cell_records", str(depth_quadrature.max_active_cell_records)),
        ("depth_fallback_bin_response_count", str(fallback_bins)),
        ("depth_active_pdf_support_missing", str(pdf_support_missing).lower()),
        ("scalar_bin_response_evaluations", str(scalar_calls)),
        ("bin_depth_gl4_samples", str(depth_samples)),
        ("max_bin_response_evaluations", str(options.max_bin_response_evaluations)),
        ("max_depth_samples", str(options.max_depth_samples)),
    ))
    spectra = []
    for index, source in enumerate(sources):
        counts = tuple(_finite_sum((total, correction))
                       for total, correction in zip(totals[index], corrections[index], strict=True))
        spectrum = derive_spectrum(
            source, x=output_energy_centers_mev,
            y=tuple(y/(b-a) for y, a, b in zip(counts, output_edges, output_edges[1:])),
            model=f"{source.model}+{PROTON_PANEL_MODEL}", location=SpectrumLocation.BEHIND_SHIELD,
            shielding=ShieldingDescriptor(material="aluminium", areal_density_g_cm2=thickness_g_cm2),
            ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE, bin_edges=output_edges,
            additional_dataset_refs=_DATA_REFS,
            transformation=TransformationStep(PROTON_PANEL_MODEL, "1", (
                ("incident_bin_operator", "integral_linear_point_source_times_vector_response"),
                ("incident_quadrature", "fixed_gl4_subpanels_local_fraction_source_weights"),
                ("incident_quadrature_status", "unqualified_fixed_rule"),
                ("incident_quadrature_estimated_error", "unavailable"),
                ("subdivisions", str(options.subdivisions)),
                ("source_grid_remapped", "false"), ("implicit_time_factor_applied", "false"),
                ("input_source_node_count", str(len(source.x))),
                ("output_node_count", str(len(output_energy_centers_mev))),
                ("source_batch_index", str(index)),
                ("source_integrals", json.dumps(source_records[index], sort_keys=True, allow_nan=False)),
                ("response_evaluations_shared_batch", str(len(cache))),
                ("max_response_evaluations", str(options.max_response_evaluations)),
                ("response_resolution_limited_panels", str(limited)),
                ("omitted_unsupported_intervals", str(len(omitted))),
                ("unknown_contribution_policy", "omission_is_unknown_not_zero"),
                ("depth_steps", str(depth_steps)),
                ("survival_integration_steps", str(survival_integration_steps)),
                ("thickness_g_cm2", f"{thickness_g_cm2:.17g}"),
                ("birth_survival_partition", "per_mapping_exact_reuse"),
                ("depth_partition_strategy", options.depth_partition_strategy),
                ("coupled_outer_source_nodes_added", "false"),
                *depth_parameters,
                ("mf6_reference_frame", "centre_of_mass_lct_3"),
                ("mf6_cm_to_lab_transform", "not_included"),
                ("secondary_angular_transport", "not_included"),
                ("higher_generation_cascade", "not_included"),
            )),
        )
        spectra.append(mark_spectrum_incomplete(spectrum, *common_reasons))
    return SecondaryPanelResult(tuple(spectra), diagnostics)
