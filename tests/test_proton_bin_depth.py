"""Independent checks of fixed-energy, original-output-bin depth scheduling.

Synthetic R(E)=cE supplies the geometric reference. These tests qualify
neither the physical transport model nor a fixed outer incident quadrature.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, replace
from math import exp, fsum, sqrt
from typing import Any, MutableMapping, cast

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode, RadiationProductKind
from radar.nuclear.tendl import TendlIncidentEnergySupport
from radar.shielding import proton_al_secondary as secondary
from radar.shielding import proton_bin_depth as bin_depth
from radar.shielding import proton_incident_panels as panels
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, log_bin_edges_from_centers
from radar.shielding.proton_al_secondary import (
    Al27CrossSectionTable,
    DepthCrossingQuadrature,
    SecondaryProtonKernel,
    SecondaryProtonProductDistribution,
)
from radar.shielding.proton_al_survival import (
    AL27_MOLAR_MASS_G_MOL,
    AVOGADRO_CONSTANT_MOL_INV,
    BARN_CM2,
    Al27NonelasticCrossSectionTable,
)
from test_gcr_pipeline import _typed_mode_gcr_spectrum


_PRODUCTION = AVOGADRO_CONSTANT_MOL_INV / AL27_MOLAR_MASS_G_MOL * 2.0 * BARN_CM2


def _stopping(scale: float = 1.0) -> ProtonAlRangeEnergyTable:
    return ProtonAlRangeEnergyTable(
        energy_mev=(0.125, 20.0), range_g_cm2=(0.125 * scale, 20.0 * scale),
        stopping_mev_cm2_g=(1.0 / scale, 1.0 / scale),
    )


def _kernel(
    birth: tuple[float, float] = (1.1, 4.5), *, mt3: float = 3.0,
) -> SecondaryProtonKernel:
    return SecondaryProtonKernel(
        products=(SecondaryProtonProductDistribution(
            mt=5, product_index=0, incident_energy_mev=(0.125, 20.0),
            yield_value=(1.0, 1.0), emitted_energy_mev_by_incident=(birth,) * 2,
            pdf_per_mev_by_incident=((1.0 / (birth[1] - birth[0]), 0.0),) * 2,
        ),),
        cross_sections_by_mt={5: Al27CrossSectionTable(
            mt=5, energy_mev=(0.125, 20.0), sigma_barn=(2.0, 2.0),
        )},
        nonelastic_cross_section=Al27NonelasticCrossSectionTable(
            mt=3, energy_mev=(0.125, 20.0), sigma_barn=(mt3, mt3),
        ),
    )


def _source(mode: AssessmentMode, amplitude: float = 1.0) -> Spectrum1D:
    kind = (RadiationProductKind.MAXIMUM_FLUX if mode is AssessmentMode.PEAK
            else RadiationProductKind.MISSION_FLUENCE)
    return replace(_typed_mode_gcr_spectrum(kind=kind, incomplete=True),
                   x=(7.0, 8.0), y=(amplitude, amplitude))


def _full_reference(
    *, entrance: float, centers: tuple[float, ...], edges: tuple[float, ...],
    thickness: float, kernel: SecondaryProtonKernel | None = None,
    table: ProtonAlRangeEnergyTable | None = None, depth_steps: int = 1,
) -> secondary._SingleIncidentResponse:
    table = _stopping() if table is None else table
    kernel = _kernel() if kernel is None else kernel
    cross_section = kernel.nonelastic_cross_section
    optical = (None if cross_section is None else secondary._build_nonelastic_optical_depth_table(
        stopping_table=table, cross_section_table=cross_section,
    ))
    knots = secondary._secondary_exit_depth_knots(
        output_edges_mev=edges, thickness_g_cm2=thickness,
        stopping_table=table, kernel=kernel,
    )
    return secondary._single_incident_secondary_response(
        entrance_energy_mev=entrance, output_centers_mev=centers, output_edges_mev=edges,
        thickness_g_cm2=thickness, depth_steps=depth_steps, survival_integration_steps=64,
        stopping_table=table, kernel=kernel, optical_depth_table=optical,
        incident_energy_knots=secondary._active_cell_incident_energy_knots(
            stopping_table=table, kernel=kernel,
        ), exit_depth_knots_g_cm2=knots, reuse_birth_survival_partition=True,
    )


def _uniform_mass_integral(
    lo: float, hi: float, birth: tuple[float, float], thickness: float,
) -> float:
    """Independent exact integral over residual depth of a uniform birth PDF."""
    lower, upper = birth

    def integrated_cdf(edge: float) -> float:
        return 0.5 / (upper - lower) * (
            max(0.0, edge + thickness - lower)**2 - max(0.0, edge - lower)**2
            - max(0.0, edge + thickness - upper)**2 + max(0.0, edge - upper)**2
        )

    return integrated_cdf(hi) - integrated_cdf(lo)


def _plan(**overrides: Any) -> bin_depth.BinDepthPlan:
    table = overrides.pop("stopping_table", _stopping())
    kernel = overrides.pop("kernel", _kernel())
    centers = overrides.pop("output_centers_mev", (0.5, 1.0, 2.0, 4.0))
    edges = overrides.pop("output_edges_mev", None)
    if edges is None:
        edges = log_bin_edges_from_centers(centers)
    arguments: dict[str, Any] = {
        "entrance_energy_mev": 8.0, "output_centers_mev": centers,
        "output_edges_mev": edges,
        "thickness_g_cm2": 0.2, "stopping_table": table, "kernel": kernel,
        "incident_energy_knots": secondary._active_cell_incident_energy_knots(
            stopping_table=table, kernel=kernel,
        ), "depth_steps": 1,
    }
    arguments.update(overrides)
    return bin_depth.prepare_bin_depth_plan(**arguments)


def _partition_nodes(partition: bin_depth.BinDepthPartition) -> set[float]:
    return set(partition.depth.knots_g_cm2).union(
        *(cell.knots_g_cm2 for cell in partition.depth.active_cells),
    )


def _panel_run(**overrides: Any) -> panels.SecondaryPanelResult:
    arguments: dict[str, Any] = {
        "sources": (_source(AssessmentMode.PEAK),), "stopping_table": _stopping(),
        "kernel": _kernel(), "output_energy_centers_mev": (0.5, 1.0, 2.0, 4.0),
        "thickness_g_cm2": 0.2, "depth_steps": 1,
        "options": panels.IncidentPanelQuadrature(
            depth_partition_strategy="per_output_bin_active_cells",
        ),
    }
    arguments.update(overrides)
    return panels.calculate_secondary_panel_spectra(**arguments)


def test_plan_preparation_is_geometry_only_and_preserves_every_original_edge_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Geometry preparation invoked transport or a coupled outer-grid builder.")

    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", forbidden)
    monkeypatch.setattr(secondary, "_single_incident_secondary_response", forbidden)
    monkeypatch.setattr(secondary, "_point_source_quadrature_boundaries", forbidden)
    centers = (0.5, 1.0, 3.0, 8.0)  # Deliberately non-geometric centre spacing.
    edges = log_bin_edges_from_centers(centers)
    plan = _plan(output_centers_mev=centers)
    assert plan.scalar_response_count == len(centers)
    assert plan.total_gl4_samples == sum(p.gl4_samples for p in plan.partitions)
    assert all(p.gl4_samples == 4 * p.interval_count for p in plan.partitions)
    for index, partition in enumerate(plan.partitions):
        assert partition.original_index == index
        assert partition.center_mev == centers[index]
        assert partition.edges_mev == edges[index:index + 2]
    with pytest.raises(FrozenInstanceError):
        plan.entrance_energy_mev = 9.0  # type: ignore[misc]


def test_executor_assembles_local_zero_index_and_preserves_all_coverage_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    centers = (0.5, 1.0, 3.0, 8.0)
    edges = log_bin_edges_from_centers(centers)
    plan = _plan(output_centers_mev=centers)
    calls: list[int] = []

    def response(**kwargs: Any) -> secondary._SingleIncidentResponse:
        center, = kwargs["output_centers_mev"]
        index = centers.index(center)
        calls.append(index)
        assert kwargs["entrance_energy_mev"] == 8.0
        assert kwargs["output_edges_mev"] == edges[index:index + 2]
        assert kwargs["depth_steps"] == 1 and kwargs["survival_integration_steps"] == 64
        assert kwargs["reuse_birth_survival_partition"] is True
        return secondary._SingleIncidentResponse(
            counts=(10.0 + index,), reaction_energies=(7.0 - index, 8.0),
            attenuation_energies=(0.5, 9.0 + index),
            stopped_below_range_support=index == 1, range_domain_mappings=index,
            production_samples=index + 1, attenuation_missing=index == 2,
        )

    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", response)
    result = bin_depth.calculate_bin_depth_response(plan)
    assert calls == list(range(len(centers)))
    assert result.counts == (10.0, 11.0, 12.0, 13.0)
    assert result.reaction_energies == (4.0, 8.0)
    assert result.attenuation_energies == (0.5, 12.0)
    assert result.stopped_below_range_support and result.attenuation_missing
    assert result.range_domain_mappings == 6 and result.production_samples == 10


@pytest.mark.parametrize("entrance", (8.0, 12.0))
@pytest.mark.parametrize("depth_steps", (1, 3))
def test_each_original_bin_matches_uniform_pdf_analytic_mass_and_full_union(
    entrance: float, depth_steps: int,
) -> None:
    centers = (0.5, 1.0, 2.0, 4.0)
    edges = log_bin_edges_from_centers(centers)
    thickness = 0.2
    plan = _plan(entrance_energy_mev=entrance, depth_steps=depth_steps)
    result = bin_depth.calculate_bin_depth_response(plan)
    reference = _full_reference(
        entrance=entrance, centers=centers, edges=edges,
        thickness=thickness, depth_steps=depth_steps,
    )
    attenuation = exp(-AVOGADRO_CONSTANT_MOL_INV / AL27_MOLAR_MASS_G_MOL
                      * 3.0 * BARN_CM2 * thickness)
    expected = tuple(_PRODUCTION * attenuation * _uniform_mass_integral(
        lo, hi, (1.1, 4.5), thickness,
    ) for lo, hi in zip(edges, edges[1:]))
    assert result.counts == pytest.approx(expected, rel=2e-11, abs=1e-15)
    assert result.counts == pytest.approx(reference.counts, rel=2e-11, abs=1e-15)
    assert fsum(result.counts) == pytest.approx(_PRODUCTION * attenuation * thickness, rel=2e-11)
    assert not plan.pdf_support_missing and plan.budget_exceeded_count == 0


def test_range_gate_outside_positive_pdf_is_not_removed() -> None:
    kernel = _kernel((2.0, 3.0), mt3=0.0)
    plan = _plan(entrance_energy_mev=10.0, output_centers_mev=(10.0,),
                 output_edges_mev=(1.0, 19.5), thickness_g_cm2=3.0, kernel=kernel)
    # Full bin mapping only exists for d>=2.5. Rmax=20 is far outside the PDF,
    # yet dropping this gate would incorrectly integrate missing depth paths.
    assert 2.5 in _partition_nodes(plan.partitions[0])
    result = bin_depth.calculate_bin_depth_response(plan)
    assert result.counts == pytest.approx((0.5 * _PRODUCTION,), rel=2e-12)
    assert result.range_domain_mappings > 0
    assert result.counts == pytest.approx(_full_reference(
        entrance=10.0, centers=(10.0,), edges=(1.0, 19.5), thickness=3.0, kernel=kernel,
    ).counts, rel=2e-12)


def test_mt3_whole_mapping_gate_outside_pdf_keeps_nonzero_policy_switch() -> None:
    kernel = _kernel((2.3, 2.4), mt3=300.0)
    assert kernel.nonelastic_cross_section is not None
    kernel = replace(kernel, nonelastic_cross_section=replace(
        kernel.nonelastic_cross_section,
        incident_energy_support=TendlIncidentEnergySupport(
            minimum_mev=0.125, maximum_mev=2.75, dataset_ref="synthetic_mt3_policy_gate",
        ),
    ))
    plan = _plan(entrance_energy_mev=2.5, output_centers_mev=(1.25,),
                 output_edges_mev=(1.0, 1.5), thickness_g_cm2=2.0,
                 kernel=kernel, depth_steps=16)
    assert any(abs(d - 0.75) < 1e-14 for d in _partition_nodes(plan.partitions[0]))
    result = bin_depth.calculate_bin_depth_response(plan)
    # At d=.75, birth bounds [2.25,2.75] contain the positive PDF [2.3,2.4].
    # Before this whole-bin MT3 gate the legacy secondary survival is unity;
    # after it, primary+secondary survival is exp(-a*T).
    a = AVOGADRO_CONSTANT_MOL_INV / AL27_MOLAR_MASS_G_MOL * 300.0 * BARN_CM2
    rising = exp(-a * .6) * (1.0 - exp(-a * .1) * (1.0 + a * .1)) / (.1 * a*a)
    before_gate = (exp(-a * .7) - exp(-a * .75)) / a
    expected = _PRODUCTION * (rising + before_gate + .4 * exp(-2.0 * a))
    assert result.counts == pytest.approx((expected,), rel=2e-10)
    assert result.attenuation_missing
    assert result.counts == pytest.approx(_full_reference(
        entrance=2.5, centers=(1.25,), edges=(1.0, 1.5), thickness=2.0,
        kernel=kernel, depth_steps=16,
    ).counts, rel=2e-10)


def test_mass_range_geometry_does_not_subtract_mev_from_thickness() -> None:
    plan = _plan(stopping_table=_stopping(2.0), kernel=_kernel((2.0, 3.0), mt3=0.0),
                 output_centers_mev=(1.25,), output_edges_mev=(1.0, 1.5),
                 thickness_g_cm2=4.0)
    nodes = _partition_nodes(plan.partitions[0])
    for expected in (1.0, 2.0, 3.0):
        assert any(abs(actual - expected) < 1e-14 for actual in nodes)


@pytest.mark.parametrize("steps", (1, 2))
def test_narrow_nonzero_exit_window_survives_without_dense_uniform_depths(steps: int) -> None:
    lower = 1.0 / sqrt(7.0)
    kernel = _kernel((0.39, 0.3901))
    plan = _plan(output_centers_mev=(1.0,), output_edges_mev=(lower, 2.0),
                 thickness_g_cm2=3.0, kernel=kernel, depth_steps=steps)
    result = bin_depth.calculate_bin_depth_response(plan)
    attenuation = exp(-AVOGADRO_CONSTANT_MOL_INV / AL27_MOLAR_MASS_G_MOL
                      * 3.0 * BARN_CM2 * 3.0)
    # For each birth b, the contributing depth length is b-lower. Averaging
    # a uniform histogram gives its midpoint; uniform depth nodes miss it.
    expected = _PRODUCTION * attenuation * (0.5 * (0.39 + 0.3901) - lower)
    assert 0.0 < expected < 0.001
    assert result.counts == pytest.approx((expected,), rel=2e-10)
    assert result.counts == pytest.approx(_full_reference(
        entrance=8.0, centers=(1.0,), edges=(lower, 2.0), thickness=3.0,
        kernel=kernel, depth_steps=steps,
    ).counts, rel=2e-10)


def test_plan_snapshots_mutable_kernel_mapping_without_altering_original() -> None:
    original = _kernel()
    mapping = dict(original.cross_sections_by_mt)
    kernel = replace(original, cross_sections_by_mt=mapping)
    plan = _plan(kernel=kernel)
    mapping[5] = replace(mapping[5], sigma_barn=(200.0, 200.0))
    assert kernel.cross_sections_by_mt[5].sigma_barn == (200.0, 200.0)
    assert plan.kernel.cross_sections_by_mt[5].sigma_barn == (2.0, 2.0)
    with pytest.raises(TypeError):
        cast(MutableMapping[int, Al27CrossSectionTable], plan.kernel.cross_sections_by_mt)[5] = mapping[5]
    result = bin_depth.calculate_bin_depth_response(plan)
    assert result.counts == _full_reference(
        entrance=8.0, centers=plan.output_centers_mev, edges=plan.output_edges_mev,
        thickness=0.2, kernel=original,
    ).counts


def test_omitting_a_canonical_physical_knot_fails_before_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel = _kernel()
    kernel = replace(kernel, cross_sections_by_mt={5: replace(
        kernel.cross_sections_by_mt[5], energy_mev=(0.125, 5.0, 20.0),
        sigma_barn=(2.0, 3.0, 2.0),
    )})

    def forbidden(**kwargs: Any) -> Any:
        pytest.fail("A plan missing physical primary knots reached transport.")

    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", forbidden)
    with pytest.raises(ValueError, match="canonical"):
        _plan(kernel=kernel, incident_energy_knots=(0.125, 20.0))


@pytest.mark.parametrize("kind", ("scalar", "depth"))
def test_plan_work_cap_fails_before_any_transport(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(**kwargs: Any) -> Any:
        pytest.fail("Preflight work cap was checked after response work.")

    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", forbidden)
    limits = ({"max_scalar_response_evaluations": 3} if kind == "scalar"
              else {"max_depth_samples": 1})
    with pytest.raises(ValueError):
        _plan(**limits)


@pytest.mark.parametrize("kind", ("energy", "bin_order"))
def test_prepared_plan_cannot_be_rebound_to_another_energy_or_shuffled_bins(
    kind: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan()

    def forbidden(**kwargs: Any) -> Any:
        pytest.fail("A structurally altered plan reached response execution.")

    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", forbidden)
    with pytest.raises(ValueError):
        altered = (replace(plan, entrance_energy_mev=9.0) if kind == "energy"
                   else replace(plan, partitions=tuple(reversed(plan.partitions))))
        bin_depth.calculate_bin_depth_response(altered)


def test_single_bin_partition_overflow_preserves_other_bin_counts_and_records_fallback() -> None:
    narrow = _kernel((0.39, 0.3901))
    broad = replace(narrow.products[0], product_index=1,
                    emitted_energy_mev_by_incident=((3.0, 4.0),) * 2,
                    pdf_per_mev_by_incident=((1.0, 0.0),) * 2)
    kernel = replace(narrow, products=(*narrow.products, broad))
    centers = (1.0, 7.0, 8.0)
    complete = _plan(kernel=kernel, output_centers_mev=centers, thickness_g_cm2=3.0,
                     depth_options=DepthCrossingQuadrature(max_depth_knots=4096))
    limited = _plan(kernel=kernel, output_centers_mev=centers, thickness_g_cm2=3.0,
                    depth_options=DepthCrossingQuadrature(max_depth_knots=2))
    assert [p.depth.budget_exceeded for p in limited.partitions] == [True, False, False]
    assert limited.budget_exceeded_count == 1
    assert limited.partitions[0].depth.knots_g_cm2 == ()
    assert limited.partitions[0].depth.active_cells == ()
    left = bin_depth.calculate_bin_depth_response(limited)
    right = bin_depth.calculate_bin_depth_response(complete)
    assert left.counts[0] > 0.0  # Fallback is evaluated, not replaced by zero.
    assert left.counts[1] == right.counts[1] > 0.0
    assert left.counts[2] == right.counts[2] == 0.0


def test_missing_pdf_is_explicit_in_plan_and_panel_warnings() -> None:
    kernel = _kernel((3.0, 4.0))
    kernel = replace(kernel, products=(replace(
        kernel.products[0], pdf_incident_energy_mev=(6.0, 20.0),
    ),))
    plan = _plan(kernel=kernel, thickness_g_cm2=3.0)
    assert plan.pdf_support_missing
    result = _panel_run(kernel=kernel, thickness_g_cm2=3.0)
    assert secondary.PROTON_AL_SECONDARY_ACTIVE_PDF_SUPPORT_REASON in result.spectra[0].incomplete_reasons
    assert any(y > 0 for y in result.spectra[0].y)  # Known production is not discarded.
    assert result.diagnostics["normative_export_allowed"] is False


@pytest.mark.parametrize("budget", ("scalar", "depth"))
def test_panel_work_budget_never_returns_a_partially_populated_spectrum(
    budget: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[float] = []

    def forbidden(**kwargs: Any) -> Any:
        calls.append(kwargs["entrance_energy_mev"])
        pytest.fail("A trivially insufficient batch work cap reached transport.")

    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", forbidden)
    limits = ({"max_bin_response_evaluations": 1} if budget == "scalar"
              else {"max_depth_samples": 1})
    with pytest.raises(ValueError):
        _panel_run(options=panels.IncidentPanelQuadrature(
            depth_partition_strategy="per_output_bin_active_cells", **limits,
        ))
    assert calls == []


def test_cumulative_depth_cap_stops_before_second_vector_and_returns_no_partial_spectrum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This fixture has exactly one source panel [7,8]. Its first GL4 response
    # consumes the complete allowed work; the next vector must not start.
    first_energy = 7.5 + 0.5 * secondary._GAUSS_LEGENDRE_4_NODES[0]
    first_plan = _plan(entrance_energy_mev=first_energy)
    calls: list[float] = []

    def response(**kwargs: Any) -> secondary._SingleIncidentResponse:
        energy = float(kwargs["entrance_energy_mev"])
        calls.append(energy)
        return secondary._SingleIncidentResponse(
            counts=(1.0,), reaction_energies=(energy, energy), attenuation_energies=(energy, energy),
            stopped_below_range_support=False, range_domain_mappings=0,
            production_samples=1, attenuation_missing=False,
        )

    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", response)
    with pytest.raises(ValueError, match="depth|Depth"):
        _panel_run(options=panels.IncidentPanelQuadrature(
            depth_partition_strategy="per_output_bin_active_cells",
            max_depth_samples=first_plan.total_gl4_samples,
        ))
    assert calls == [first_energy] * first_plan.scalar_response_count


def test_partial_range_bins_and_missing_mt3_remain_unknown_not_qualified_zero() -> None:
    kernel = replace(_kernel(), nonelastic_cross_section=None)
    centers = (0.08, 0.5, 2.0, 4.0, 25.0)
    result = _panel_run(kernel=kernel, output_energy_centers_mev=centers)
    output = result.spectra[0]
    assert output.bin_edges == log_bin_edges_from_centers(centers)
    assert output.y[0] == output.y[-1] == 0.0
    assert any(value > 0.0 for value in output.y[1:-1])
    assert secondary.PROTON_AL_SECONDARY_ATTENUATION_MISSING_REASON in output.incomplete_reasons
    assert any(reason.startswith(secondary.PROTON_AL_SECONDARY_TRANSPORT_DOMAIN_REASON_PREFIX)
               for reason in output.incomplete_reasons)
    assert result.diagnostics["full_result_error_bound_available"] is False
    assert result.diagnostics["normative_export_allowed"] is False


def test_default_strategy_never_calls_new_scheduler_or_applies_its_scalar_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("The production-default legacy strategy activated the opt-in scheduler.")

    monkeypatch.setattr(panels, "prepare_bin_depth_plan", forbidden)
    options = panels.IncidentPanelQuadrature(max_bin_response_evaluations=1, max_depth_samples=1)
    assert options.depth_partition_strategy == "shared_legacy"
    result = _panel_run(options=options)
    assert any(value > 0.0 for value in result.spectra[0].y)
    assert result.diagnostics["scalar_bin_response_evaluations"] == 0


def test_opt_in_changes_only_depth_scheduling_not_outer_nodes_mass_or_time_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = (_source(AssessmentMode.CUMULATIVE, 3.0), _source(AssessmentMode.PEAK, 2.0))
    before = tuple(asdict(s) for s in sources)
    legacy_energies: list[float] = []
    scalar_energies: list[float] = []

    def response(**kwargs: Any) -> secondary._SingleIncidentResponse:
        energy = float(kwargs["entrance_energy_mev"])
        centers = kwargs["output_centers_mev"]
        edges = kwargs["output_edges_mev"]
        (scalar_energies if len(centers) == 1 else legacy_energies).append(energy)
        return secondary._SingleIncidentResponse(
            counts=tuple((hi-lo) * (energy+1.0) for lo, hi in zip(edges, edges[1:])),
            reaction_energies=(energy, energy), attenuation_energies=(energy, energy),
            stopped_below_range_support=False, range_domain_mappings=0,
            production_samples=1, attenuation_missing=False,
        )

    monkeypatch.setattr(panels, "_single_incident_secondary_response", response)
    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", response)
    legacy = _panel_run(sources=sources, options=panels.IncidentPanelQuadrature())
    selected = _panel_run(sources=sources)
    assert legacy_energies and set(legacy_energies) == set(scalar_energies)
    assert len(legacy_energies) == len(set(legacy_energies))
    assert len(scalar_energies) == 4 * len(legacy_energies)
    for key in ("panel_records", "source_integrals_by_source", "panel_count",
                "common_base_partition_node_count", "unresolved_response_resolution_panels"):
        assert selected.diagnostics[key] == legacy.diagnostics[key]
    assert selected.diagnostics["planned_scalar_bin_response_evaluations"] == len(scalar_energies)
    assert selected.diagnostics["scalar_bin_response_evaluations"] == len(scalar_energies)
    assert selected.diagnostics["primitive_response_evaluations"] == len(scalar_energies)
    assert selected.diagnostics["depth_work_budget_policy"] == "entire_next_vector_preflight_no_partial_result"
    assert legacy.diagnostics["depth_work_budget_policy"] == "not_applied_shared_legacy"
    assert tuple(asdict(s) for s in sources) == before
    for source, old, output in zip(sources, legacy.spectra, selected.spectra, strict=True):
        assert output.x == old.x and output.bin_edges == old.bin_edges
        assert output.y == pytest.approx(old.y, rel=2e-14)
        assert output.y == pytest.approx((8.5 * source.y[0],) * len(output.x), rel=2e-14)
        assert output.transformation_chain[:-1] == source.transformation_chain
        assert output.assessment_mode is source.assessment_mode
        assert output.mission_duration_s == source.mission_duration_s
        assert output.y_unit is source.y_unit and output.temporal_basis is source.temporal_basis
        assert set(source.incomplete_reasons) <= set(output.incomplete_reasons)
    for flag in ("source_grid_remapped", "implicit_time_factor_applied",
                 "physical_accuracy_verified", "normative_export_allowed",
                 "full_result_error_bound_available"):
        assert selected.diagnostics[flag] is False


def test_zero_shield_remains_exact_legacy_identity_without_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Zero shield invoked the new depth scheduler.")

    monkeypatch.setattr(bin_depth, "_single_incident_secondary_response", forbidden)
    legacy = _panel_run(thickness_g_cm2=0.0, options=panels.IncidentPanelQuadrature())
    selected = _panel_run(thickness_g_cm2=0.0)
    assert selected.spectra == legacy.spectra
    assert selected.spectra[0].x == (7.0, 8.0)
    assert selected.spectra[0].bin_edges is None
    assert selected.diagnostics["response_evaluations"] == 0
