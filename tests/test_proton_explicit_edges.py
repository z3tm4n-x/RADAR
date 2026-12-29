"""Exit bins are defined by their edges, independently of incident samples."""

import pytest

from radar.shielding.proton_al import (
    resolve_proton_output_bin_edges,
    shield_proton_spectrum_primary_through_al,
)
from radar.shielding.proton_al_secondary import (
    IncidentEnergyQuadrature,
    calculate_secondary_proton_spectrum_through_al,
)
from radar.shielding.proton_al_survival import (
    apply_proton_nonelastic_survival_to_primary_spectrum,
)
from radar.shielding.proton_incident_panels import calculate_secondary_panel_spectra
from test_proton_incident_panels import OUTPUT, _kernel, _source, _stopping

# These centres normally give [1, 4, 16, 64]. Move both an inner and an outer
# boundary so that all 10-20 MeV secondaries land in the middle bin at depth 1.
EDGES = (1.0, 3.0, 20.0, 60.0)


@pytest.mark.parametrize("depth", [0.0, 1.0])
def test_primary_and_survival_integrate_over_supplied_exit_edges(depth: float) -> None:
    source = _source((1.0, 70.0), (1.0, 70.0))
    xs = _kernel().nonelastic_cross_section
    assert xs is not None
    primary = shield_proton_spectrum_primary_through_al(
        spectrum=source, table=_stopping(), thickness_g_cm2=depth,
        output_energy_centers_mev=OUTPUT, output_bin_edges_mev=EDGES,
    )
    survived = apply_proton_nonelastic_survival_to_primary_spectrum(
        spectrum=source, stopping_table=_stopping(), cross_section_table=xs,
        thickness_g_cm2=depth, output_energy_centers_mev=OUTPUT, output_bin_edges_mev=EDGES,
    )
    # Linear R(E)=E, incoming density E, zero nonelastic loss: average E_out+1.
    for result in (primary, survived):
        if depth == 0:
            assert result.x == source.x and result.bin_edges == source.bin_edges
            assert result.y == source.y
            continue
        assert result.bin_edges == EDGES
        assert result.y == pytest.approx((3.0, 12.5, 41.0))


@pytest.mark.parametrize("depth", [0.0, 1.0])
def test_every_secondary_operator_honours_explicit_edges_only_at_positive_depth(depth: float) -> None:
    source = _source((32.0, 40.0, 48.0))
    panel = calculate_secondary_panel_spectra(
        sources=(source,), stopping_table=_stopping(), kernel=_kernel(),
        thickness_g_cm2=depth, output_energy_centers_mev=OUTPUT, output_bin_edges_mev=EDGES,
        depth_steps=1,
    )
    results = [
        calculate_secondary_proton_spectrum_through_al(
            incident_spectrum=source, stopping_table=_stopping(), kernel=_kernel(),
            thickness_g_cm2=depth, output_energy_centers_mev=OUTPUT, output_bin_edges_mev=EDGES,
            depth_steps=1, incident_quadrature=options,
        )
        for options in (None, IncidentEnergyQuadrature())
    ]
    for result in (*results, *panel.spectra):
        if depth == 0:
            assert result.x == source.x and result.bin_edges == source.bin_edges
            assert not any(result.y)
        else:
            assert result.x == OUTPUT and result.bin_edges == EDGES
            assert result.y[0] == result.y[2] == 0
            assert result.y[1] > 0


@pytest.mark.parametrize("edges", [
    (), EDGES[:-1], (*EDGES, 80.0), (0.0, *EDGES[1:]), (True, *EDGES[1:]),
    (float("nan"), *EDGES[1:]), (*EDGES[:-1], float("inf")),
    (2.0, 3.0, 20.0, 60.0), (1.0, 10.0, 9.0, 60.0), (1.0, 3.0, 20.0, 32.0),
])
def test_invalid_edges_are_not_replaced_by_log_edges(edges: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        resolve_proton_output_bin_edges(OUTPUT, edges)


def test_edges_require_centres_even_with_no_shield() -> None:
    with pytest.raises(ValueError, match="centres"):
        shield_proton_spectrum_primary_through_al(
            spectrum=_source((1.0, 70.0)), table=_stopping(), thickness_g_cm2=0.0,
            output_bin_edges_mev=EDGES,
        )
