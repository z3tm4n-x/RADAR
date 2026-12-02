"""Opt-in fixed-entrance-energy scheduling on ORIGINAL output-bin partitions.

Each scalar bin reuses the unchanged MF3/MF6, depth, range and survival
operators. Crossings belonging only to another bin are not integration
boundaries for this bin. This changes numerical scheduling, not the physical
operator; equality of continuum integrals is not bitwise GL4 equivalence or
a convergence/physical qualification. No source or outer grid is constructed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from math import isfinite
from numbers import Real
from types import MappingProxyType

from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.proton_al_secondary import (
    DepthCrossingQuadrature,
    SecondaryProtonKernel,
    _active_cell_incident_energy_knots,
    _build_nonelastic_optical_depth_table,
    _depth_quadrature_intervals,
    _ExitDepthPartition,
    _prepare_active_exit_depth_partition,
    _prepare_primary_pdf_crossing_cells,
    _SingleIncidentResponse,
    _single_incident_secondary_response,
)


@dataclass(frozen=True)
class BinDepthPartition:
    """One original output bin, including its whole-partition fallback state."""

    original_index: int
    center_mev: float
    edges_mev: tuple[float, float]
    depth: _ExitDepthPartition
    interval_count: int
    gl4_samples: int
    pdf_support_missing: bool


@dataclass(frozen=True)
class BinDepthPlan:
    """Immutable, sealed geometry and physical inputs for one response vector.

    ``scalar_response_count`` counts calls to the existing one-bin response,
    not vector responses. ``total_gl4_samples`` counts depth samples including
    common incident work repeated across bins. ``sum_crossing_records`` is
    common plus attached cell-event records, summed across all original bins.
    A fallback is explicit and confined to its bin; it never certifies closure.
    """

    entrance_energy_mev: float
    output_centers_mev: tuple[float, ...]
    output_edges_mev: tuple[float, ...]
    thickness_g_cm2: float
    stopping_table: ProtonAlRangeEnergyTable
    kernel: SecondaryProtonKernel
    incident_energy_knots: tuple[float, ...]
    depth_steps: int
    depth_options: DepthCrossingQuadrature
    partitions: tuple[BinDepthPartition, ...]
    pdf_support_missing: bool
    total_gl4_samples: int
    scalar_response_count: int
    budget_exceeded_count: int
    max_unique_crossings: int
    sum_crossing_records: int
    _seal: tuple[object, ...] = field(default=(), repr=False, compare=False)


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive non-boolean integer.")


def _optional_budget(value: int | None, name: str) -> None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{name} must be a nonnegative non-boolean integer.")


def _finite_real(value: float, name: str, *, allow_zero: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}.")


def _increasing_tuple(values: tuple[float, ...], name: str, minimum_count: int) -> None:
    if not isinstance(values, tuple) or len(values) < minimum_count:
        raise ValueError(f"{name} must be an immutable tuple with enough nodes.")
    for value in values:
        _finite_real(value, name)
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError(f"{name} must increase strictly; no knots may be merged.")


def _plan_signature(plan: BinDepthPlan) -> tuple[object, ...]:
    # Exact immutable structural identity, not a process-dependent hash or an
    # equality tolerance. dataclasses.replace retains the old seal and is thus
    # rejected if it changes E, geometry, physics, partitions or work counts.
    return tuple(getattr(plan, item.name) for item in fields(plan) if item.name != "_seal")


def prepare_bin_depth_plan(
    *,
    entrance_energy_mev: float,
    output_centers_mev: tuple[float, ...],
    output_edges_mev: tuple[float, ...],
    thickness_g_cm2: float,
    stopping_table: ProtonAlRangeEnergyTable,
    kernel: SecondaryProtonKernel,
    incident_energy_knots: tuple[float, ...],
    depth_steps: int = 24,
    depth_options: DepthCrossingQuadrature = DepthCrossingQuadrature(),
    max_scalar_response_evaluations: int | None = None,
    max_depth_samples: int | None = None,
) -> BinDepthPlan:
    """Prepare every original bin without a transport-response evaluation.

    Only the existing complete-or-explicit-fallback reachable-cell builder is
    used. No PDF-envelope/magnitude filtering, support clipping, reconstructed
    singleton bin edges, adaptive incident grid or coupled outer knots occur.
    Optional per-vector work limits reject before *any* response; the caller
    remains responsible for a full-invocation budget across entrance energies.
    """
    _finite_real(entrance_energy_mev, "Entrance energy")
    _finite_real(thickness_g_cm2, "Al thickness", allow_zero=True)
    _positive_integer(depth_steps, "Depth steps")
    _optional_budget(max_scalar_response_evaluations, "Scalar-response budget")
    _optional_budget(max_depth_samples, "Depth-sample budget")
    _increasing_tuple(output_centers_mev, "Original output centres", 1)
    _increasing_tuple(output_edges_mev, "Original output edges", 2)
    _increasing_tuple(incident_energy_knots, "Physical incident knots", 2)
    if len(output_edges_mev) != len(output_centers_mev)+1 or any(
        not lower < center < upper for center, lower, upper in zip(
            output_centers_mev, output_edges_mev[:-1], output_edges_mev[1:], strict=False,
        )
    ):
        raise ValueError("Every original centre must lie within its original edge pair.")
    if not isinstance(depth_options, DepthCrossingQuadrature):
        raise ValueError("Explicit DepthCrossingQuadrature options are required.")
    if not isinstance(stopping_table, ProtonAlRangeEnergyTable):
        raise ValueError("A proton aluminium stopping table is required.")
    if not isinstance(kernel, SecondaryProtonKernel) or not kernel.products:
        raise ValueError("A populated secondary proton kernel is required.")
    if not stopping_table.energy_mev[0] <= entrance_energy_mev <= stopping_table.energy_mev[-1]:
        raise ValueError("Entrance energy is outside the stopping-table domain.")
    if (incident_energy_knots[0] < stopping_table.energy_mev[0]
            or incident_energy_knots[-1] > stopping_table.energy_mev[-1]):
        raise ValueError("Physical incident knots must remain inside the stopping-table domain.")
    if incident_energy_knots != _active_cell_incident_energy_knots(
        stopping_table=stopping_table, kernel=kernel,
    ):
        raise ValueError("The complete canonical physical incident-knot tuple is required.")
    if (max_scalar_response_evaluations is not None
            and len(output_centers_mev) > max_scalar_response_evaluations):
        raise ValueError("The complete scalar-response count exceeds its budget; no responses evaluated.")

    # The physical dataclasses contain immutable tuple data. Copy the one
    # mutable mapping so caller edits cannot silently change a prepared plan.
    try:
        hash((stopping_table, kernel.products, tuple(kernel.cross_sections_by_mt.items()),
              kernel.nonelastic_cross_section, kernel.incident_energy_support))
    except TypeError as error:
        raise ValueError("Prepared physical tables must contain immutable tuple data.") from error
    bound_kernel = replace(kernel, cross_sections_by_mt=MappingProxyType(dict(kernel.cross_sections_by_mt)))
    r0 = stopping_table.range_at_energy(entrance_energy_mev)
    primary_cells = _prepare_primary_pdf_crossing_cells(
        incident_energy_knots=incident_energy_knots, source_range_intervals=((r0, r0),),
        thickness_g_cm2=thickness_g_cm2, stopping_table=stopping_table, kernel=bound_kernel,
    )
    missing = any(cell.pdf_support_missing for cell in primary_cells)
    partitions = []
    total_samples = 0
    for index, center in enumerate(output_centers_mev):
        edges = (output_edges_mev[index], output_edges_mev[index+1])
        depth = _prepare_active_exit_depth_partition(
            output_edges_mev=edges, thickness_g_cm2=thickness_g_cm2,
            stopping_table=stopping_table, kernel=bound_kernel, options=depth_options,
            primary_cells=primary_cells, source_range_intervals=((r0, r0),),
        )
        intervals = _depth_quadrature_intervals(
            entrance_energy_mev=entrance_energy_mev, thickness_g_cm2=thickness_g_cm2,
            depth_steps=depth_steps, stopping_table=stopping_table,
            incident_energy_knots_mev=incident_energy_knots,
            exit_depth_knots_g_cm2=depth.knots_g_cm2, active_exit_cells=depth.active_cells,
        )
        samples = 4*len(intervals)
        total_samples += samples
        if max_depth_samples is not None and total_samples > max_depth_samples:
            raise ValueError("The complete depth-sample count exceeds its budget; no responses evaluated.")
        partitions.append(BinDepthPartition(index, center, edges, depth, len(intervals), samples, missing))
    plan = BinDepthPlan(
        entrance_energy_mev, output_centers_mev, output_edges_mev, thickness_g_cm2,
        stopping_table, bound_kernel, incident_energy_knots, depth_steps, depth_options,
        tuple(partitions), missing, total_samples, len(partitions),
        sum(part.depth.budget_exceeded for part in partitions),
        max((part.depth.unique_depth_count for part in partitions), default=0),
        sum(len(part.depth.knots_g_cm2)+sum(len(cell.knots_g_cm2) for cell in part.depth.active_cells)
            for part in partitions),
    )
    return replace(plan, _seal=_plan_signature(plan))


def calculate_bin_depth_response(
    plan: BinDepthPlan, *, survival_integration_steps: int = 64,
) -> _SingleIncidentResponse:
    """Assemble scalar original-bin responses with only the bound plan's inputs.

    No physical/table/geometry keyword arguments are accepted here: an optical
    table is built by the existing formula from the bound input once per vector.
    The extrema are hulls, flags are ORs, and sample/domain counters are SUMS
    of scalar-bin work (not the previous vector-depth counter semantics).
    """
    _positive_integer(survival_integration_steps, "Survival integration steps")
    if not isinstance(plan, BinDepthPlan) or not plan._seal or plan._seal != _plan_signature(plan):
        raise ValueError("A genuine unchanged prepared BinDepthPlan is required.")
    cross_section = plan.kernel.nonelastic_cross_section
    optical = (None if cross_section is None else _build_nonelastic_optical_depth_table(
        stopping_table=plan.stopping_table, cross_section_table=cross_section,
    ))
    responses = []
    for part in plan.partitions:
        response = _single_incident_secondary_response(
            entrance_energy_mev=plan.entrance_energy_mev,
            output_centers_mev=(part.center_mev,), output_edges_mev=part.edges_mev,
            thickness_g_cm2=plan.thickness_g_cm2, depth_steps=plan.depth_steps,
            survival_integration_steps=survival_integration_steps,
            stopping_table=plan.stopping_table, kernel=plan.kernel,
            optical_depth_table=optical, incident_energy_knots=plan.incident_energy_knots,
            exit_depth_knots_g_cm2=part.depth.knots_g_cm2,
            active_exit_cells=part.depth.active_cells, reuse_birth_survival_partition=True,
        )
        if (len(response.counts) != 1 or any(not isfinite(y) or y < 0 for y in response.counts)
                or not response.reaction_energies or not response.attenuation_energies
                or any(not isfinite(e) or e <= 0
                       for e in (*response.reaction_energies, *response.attenuation_energies))):
            raise ValueError("Invalid scalar-bin secondary response.")
        responses.append(response)
    return _SingleIncidentResponse(
        counts=tuple(response.counts[0] for response in responses),
        reaction_energies=(min(e for response in responses for e in response.reaction_energies),
                           max(e for response in responses for e in response.reaction_energies)),
        attenuation_energies=(min(e for response in responses for e in response.attenuation_energies),
                              max(e for response in responses for e in response.attenuation_energies)),
        stopped_below_range_support=any(response.stopped_below_range_support for response in responses),
        range_domain_mappings=sum(response.range_domain_mappings for response in responses),
        production_samples=sum(response.production_samples for response in responses),
        attenuation_missing=any(response.attenuation_missing for response in responses),
    )
