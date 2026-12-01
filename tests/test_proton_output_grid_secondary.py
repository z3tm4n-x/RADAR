"""Independent source/output-grid checks of the secondary proton operator."""
from __future__ import annotations

from dataclasses import replace
from math import exp, fsum, isfinite, nextafter
from typing import Any, Literal

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import (
    Particle, RadiationSource, SpectrumCompleteness, SpectrumOrdinateBasis, SpectrumQuantity,
)
from radar.core.units import Unit
from radar.shielding import proton_al_secondary as secondary
from radar.shielding.proton_al import (
    ProtonAlRangeEnergyTable, log_bin_edges_from_centers, shield_proton_spectrum_primary_through_al,
)
from radar.shielding.proton_al_survival import (
    AL27_MOLAR_MASS_G_MOL, AVOGADRO_CONSTANT_MOL_INV, BARN_CM2,
    Al27NonelasticCrossSectionTable, apply_proton_nonelastic_survival_to_primary_spectrum,
)

OUTPUT = (1., 2., 4.)
Strategy = Literal["global_union", "per_output_bin", "per_output_bin_active_cells"]
STRATEGIES: tuple[Strategy, ...] = ("global_union", "per_output_bin", "per_output_bin_active_cells")


def _stopping() -> ProtonAlRangeEnergyTable:
    return ProtonAlRangeEnergyTable(energy_mev=(.1,10.), range_g_cm2=(.1,10.),
                                   stopping_mev_cm2_g=(1.,1.))


def _kernel() -> secondary.SecondaryProtonKernel:
    return secondary.SecondaryProtonKernel(
        products=(secondary.SecondaryProtonProductDistribution(
            mt=5, product_index=0, incident_energy_mev=(.1,10.), yield_value=(1.,1.),
            emitted_energy_mev_by_incident=((1.5,2.5),)*2,
            pdf_per_mev_by_incident=((1.,0.),)*2),),
        cross_sections_by_mt={5:secondary.Al27CrossSectionTable(mt=5,energy_mev=(.1,10.),sigma_barn=(2.,2.))},
        nonelastic_cross_section=Al27NonelasticCrossSectionTable(mt=3,energy_mev=(.1,10.),sigma_barn=(3.,3.)))


def _source() -> Spectrum1D:
    return Spectrum1D(x=(1.,2.,3.,4.,5.,6.,7.,8.), y=(0.,0.,0.,5.,6.,7.,0.,0.),
        x_unit=Unit.MEV, y_unit=Unit.DIFFERENTIAL_FLUENCE,
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE, particle=Particle.PROTON,
        source=RadiationSource.SEP, model="synthetic_linear_source")


def _guard_source(*, peak: bool = False) -> Spectrum1D:
    return replace(_source(), x=(3., 4., nextafter(4., float("inf")), 5., 6., 7., 8.),
        y=(1., 1., 10., 20., 30., 50., 80.),
        quantity=SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if peak else SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        completeness=SpectrumCompleteness.INCOMPLETE, incomplete_reasons=("retained_source_warning",))


def _counts(spectrum: Spectrum1D) -> float:
    assert spectrum.bin_edges is not None
    return fsum(y*(b-a) for y,a,b in zip(spectrum.y,spectrum.bin_edges,spectrum.bin_edges[1:]))


def _point_integral(spectrum: Spectrum1D) -> float:
    return fsum((b-a)*(.5*u+.5*v) for a,b,u,v in zip(spectrum.x,spectrum.x[1:],spectrum.y,spectrum.y[1:]))


def _expected(source_weight: float) -> float:
    # Synthetic R(E)=E, S(E)=1, constant production sigma=2 barn,
    # attenuation sigma=3 barn, unit-normalized uniform birth PDF. The output
    # bins retain the entire 1.4..2.5 MeV exit support; both path lengths sum t.
    atoms = AVOGADRO_CONSTANT_MOL_INV / AL27_MOLAR_MASS_G_MOL
    return source_weight * .1 * atoms * 2 * BARN_CM2 * exp(-atoms * 3 * BARN_CM2 * .1)


def _run(source: Spectrum1D, **kwargs: Any) -> Spectrum1D:
    return secondary.calculate_secondary_proton_spectrum_through_al(
        incident_spectrum=source, stopping_table=_stopping(), kernel=_kernel(),
        thickness_g_cm2=.1, depth_steps=1, **kwargs)


def _assert_output(result: Spectrum1D, source: Spectrum1D, centers: tuple[float, ...] = OUTPUT) -> None:
    assert result.x == centers and len(result.y) == len(centers)
    assert result.bin_edges == log_bin_edges_from_centers(centers)
    assert all(isfinite(y) and y >= 0 for y in result.y) and any(result.y)
    assert all(a < x < b for x,a,b in zip(result.x,result.bin_edges,result.bin_edges[1:]))
    assert result.quantity is source.quantity and result.y_unit is source.y_unit
    assert result.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
    assert result.completeness is SpectrumCompleteness.INCOMPLETE
    assert {
        "retained_source_warning", secondary.PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
        secondary.PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON,
        secondary.PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
        secondary.PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON,
    } <= set(result.incomplete_reasons)
    parameters = dict(result.transformation_chain[-1].parameters)
    assert parameters["input_source_node_count"] == str(len(source.x))
    assert parameters["output_node_count"] == str(len(centers))
    assert parameters["output_grid_policy"] == "explicit_centers_full_source_unchanged"
    assert parameters["source_grid_remapped"] == "false"


@pytest.mark.parametrize("peak", [False, True])
def test_default_incident_quadrature_keeps_full_guard_source_weights_on_separate_output(peak: bool) -> None:
    source = _guard_source(peak=peak)
    original = replace(source)
    edges = log_bin_edges_from_centers(source.x)
    # The source log-cell approximation is retained, including any zero-width
    # derived cell. Those source samples are NOT selected as output-bin centres.
    source_weight = fsum(y*(b-a) for y,a,b in zip(source.y,edges,edges[1:]))
    result = _run(source, output_energy_centers_mev=OUTPUT)
    _assert_output(result, source)
    assert _counts(result) == pytest.approx(_expected(source_weight), rel=1e-10)
    assert source == original
    assert secondary.PROTON_AL_SECONDARY_INCIDENT_BIN_QUADRATURE_REASON in result.incomplete_reasons
    assert "incident_quadrature_partition_strategy" not in dict(result.transformation_chain[-1].parameters)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("peak", [False, True])
def test_adaptive_keeps_upper_source_segments_and_guard_endpoints(
    strategy: Strategy, peak: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _guard_source(peak=peak)
    original = replace(source)
    captured = []
    prepare = secondary._prepare_incident_output_partition

    def checked(**kwargs: Any) -> Any:
        assert kwargs["source_nodes"] == source.x
        assert kwargs["output_centers"] == OUTPUT
        result = prepare(**kwargs)
        assert set(source.x) <= set(result.boundaries_mev)
        assert result.centers_mev == tuple(OUTPUT[i] for i in result.output_indices)
        captured.append(result)
        return result

    monkeypatch.setattr(secondary, "_prepare_incident_output_partition", checked)
    result = _run(source, output_energy_centers_mev=OUTPUT,
        incident_quadrature=secondary.IncidentEnergyQuadrature(partition_strategy=strategy))
    _assert_output(result, source)
    # This assertion catches the old len(output)-based source_value clamp:
    # most source weight is on the changing upper intervals beyond output N.
    assert _counts(result) == pytest.approx(_expected(_point_integral(source)), rel=1e-10)
    coarsened = replace(source, x=(source.x[0],source.x[1],*source.x[3:]),
                        y=(source.y[0],source.y[1],*source.y[3:]))
    assert abs(_point_integral(source)/_point_integral(coarsened)-1) > .02
    assert source == original and len(captured) == (1 if strategy == "global_union" else len(OUTPUT))
    assert secondary.PROTON_AL_SECONDARY_INCIDENT_BIN_QUADRATURE_REASON not in result.incomplete_reasons


@pytest.mark.parametrize("screening,reuse", [(True, False), (False, True), (True, True)])
def test_active_screening_and_survival_reuse_keep_original_source_integrals(screening: bool, reuse: bool) -> None:
    source = _guard_source()
    result = _run(source, output_energy_centers_mev=OUTPUT,
        incident_quadrature=secondary.IncidentEnergyQuadrature(
            partition_strategy="per_output_bin_active_cells", prequadrature_screening=screening,
            reuse_birth_survival_partition=reuse))
    _assert_output(result, source)
    assert _counts(result) == pytest.approx(_expected(_point_integral(source)), rel=1e-10)


@pytest.mark.parametrize("strategy", [None, *STRATEGIES])
def test_output_longer_than_source_keeps_contract_and_full_analytic_integral(strategy: Strategy | None) -> None:
    source = _guard_source()
    centers = (.8,1.,1.3,1.6,2.,2.4,2.9,3.5,4.2,5.3)
    assert len(centers) > len(source.x)
    options = None if strategy is None else secondary.IncidentEnergyQuadrature(partition_strategy=strategy)
    result = _run(source, output_energy_centers_mev=centers, incident_quadrature=options)
    _assert_output(result, source, centers)
    if options is None:
        edges = log_bin_edges_from_centers(source.x)
        weight = fsum(y*(b-a) for y,a,b in zip(source.y,edges,edges[1:]))
    else:
        weight = _point_integral(source)
    assert _counts(result) == pytest.approx(_expected(weight), rel=1e-10)


def test_nonzero_primary_survived_secondary_and_total_share_explicit_output_bins() -> None:
    source = _guard_source()
    kernel = _kernel()
    assert kernel.nonelastic_cross_section is not None
    primary = shield_proton_spectrum_primary_through_al(
        spectrum=source, table=_stopping(), thickness_g_cm2=.1, output_energy_centers_mev=OUTPUT)
    survived = apply_proton_nonelastic_survival_to_primary_spectrum(
        spectrum=source, stopping_table=_stopping(), cross_section_table=kernel.nonelastic_cross_section,
        thickness_g_cm2=.1, output_energy_centers_mev=OUTPUT)
    emitted = _run(source, output_energy_centers_mev=OUTPUT)
    total = secondary.combine_primary_and_secondary_proton_spectra(primary=survived, secondary=emitted)
    assert any(emitted.y) and any(primary.y) and any(survived.y)
    assert all(s.x == OUTPUT and s.bin_edges == primary.bin_edges for s in (survived,emitted,total))
    assert total.y == tuple(a+b for a,b in zip(survived.y,emitted.y))


@pytest.mark.parametrize("options", [None, *(secondary.IncidentEnergyQuadrature(partition_strategy=s) for s in STRATEGIES)])
def test_none_and_zero_output_grid_keep_legacy_result_and_trace(options: Any) -> None:
    source = _source()
    implicit = _run(source, incident_quadrature=options)
    explicit_none = _run(source, incident_quadrature=options, output_energy_centers_mev=None)
    assert implicit == explicit_none
    assert "output_grid_policy" not in dict(implicit.transformation_chain[-1].parameters)
    guard_source = _guard_source()
    common = dict(incident_spectrum=guard_source, stopping_table=_stopping(), kernel=_kernel(),
                  thickness_g_cm2=0., incident_quadrature=options)
    zero = secondary.calculate_secondary_proton_spectrum_through_al(**common)
    selected = secondary.calculate_secondary_proton_spectrum_through_al(**common, output_energy_centers_mev=OUTPUT)
    assert selected == zero
    assert selected.x == guard_source.x and selected.y == tuple(0. for _ in guard_source.x)
    assert selected.bin_edges == guard_source.bin_edges and selected.ordinate_basis is guard_source.ordinate_basis


def test_declared_bin_average_source_edges_are_not_replaced_by_output_edges() -> None:
    source = replace(_source(), x=(3.,4.,6.,8.), y=(1.,2.,5.,8.),
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE, bin_edges=(2.8,3.8,5.5,7.5,8.5))
    result = _run(source, output_energy_centers_mev=OUTPUT)
    assert source.bin_edges is not None
    expected_source = fsum(y*(b-a) for y,a,b in zip(source.y,source.bin_edges,source.bin_edges[1:]))
    assert _counts(result) == pytest.approx(_expected(expected_source), rel=1e-10)
    assert result.x == OUTPUT and result.bin_edges == log_bin_edges_from_centers(OUTPUT)
    assert dict(result.transformation_chain[-1].parameters)["incident_bin_operator"] == "declared_bin_average_times_bin_width"


@pytest.mark.parametrize("grid", [(), (1.,), [1.,2.], (True,2.), (1.,float("nan")),
    (1.,float("inf")), (0.,1.), (2.,1.), (1.,1.), (4.,nextafter(4.,float("inf")))])
@pytest.mark.parametrize("thickness", [0., .1])
def test_invalid_explicit_output_grid_fails_before_response_work(
    grid: Any, thickness: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(secondary, "_prepare_exit_depth_partition", lambda **kw: pytest.fail("transport work"))
    with pytest.raises(ValueError):
        secondary.calculate_secondary_proton_spectrum_through_al(
            incident_spectrum=_guard_source(), stopping_table=_stopping(), kernel=_kernel(),
            thickness_g_cm2=thickness, output_energy_centers_mev=grid)
