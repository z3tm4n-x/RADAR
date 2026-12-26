"""Step 4.5: direct secondary transport on prescribed threshold intervals."""

from math import fsum, inf, nan, sqrt

import pytest

from radar.shielding import proton_al_secondary as inner
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts import stage4_secondary_batch_operator as batch
from scripts.check_secondary_threshold_mission45 import _fold


def test_threshold_bins_match_direct_gl4_transport_in_both_modes() -> None:
    lo, hi = 190.1, 190.2
    edges = (140.0, 150.0, 160.0, 170.0)
    centers = tuple(sqrt(a * b) for a, b in zip(edges, edges[1:]))
    rows: list[batch.Row] = [
        {"x": (lo, hi), "y": (1.0, 3.0), "mode": "peak"},
        {"x": (lo, hi), "y": (4.0, 12.0), "mode": "cumulative"},
    ]
    result = _fold(rows, edges, workers=1)

    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    xs = kernel.nonelastic_cross_section
    assert xs is not None
    optical = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=xs
    )
    knots = inner._secondary_incident_energy_knots(kernel=kernel, stopping_table=stop)

    # One incident panel without internal knots. Use the roots of P4 and
    # analytical weights independently of the batch panel builder.
    outer = sqrt((15 + 2 * sqrt(30)) / 35)
    middle = sqrt((15 - 2 * sqrt(30)) / 35)
    w_outer, w_middle = (18 - sqrt(30)) / 36, (18 + sqrt(30)) / 36
    nodes = (-outer, -middle, middle, outer)
    weights = (w_outer, w_middle, w_middle, w_outer)
    half_width = (hi - lo) / 2
    energies = [lo + (1 + t) * half_width for t in nodes]
    assert result["physical_response_calls"] == 4
    assert result["energies_sha256"] == batch.digest(energies)
    terms: list[list[float]] = [[] for _ in centers]
    for energy, t, weight in zip(energies, nodes, weights, strict=True):
        response = inner._single_incident_secondary_response(
            entrance_energy_mev=energy,
            output_centers_mev=centers,
            output_edges_mev=edges,
            thickness_g_cm2=1.0,
            depth_steps=24,
            survival_integration_steps=64,
            stopping_table=stop,
            kernel=kernel,
            incident_energy_knots=knots,
            exit_depth_knots_g_cm2=(),
            optical_depth_table=optical,
            reuse_birth_survival_partition=True,
        )
        # The linear peak density from 1 to 3 is exactly 2 + t on [-1, 1].
        for column, count in zip(terms, response.counts, strict=True):
            column.append(half_width * weight * (2 + t) * count)
    expected = [fsum(column) for column in terms]
    assert min(expected) > 0

    peak, cumulative = result["rows"]
    assert peak["unit"] == "cm^-2 s^-1"
    assert cumulative["unit"] == "cm^-2"
    assert peak["edges_mev"] == cumulative["edges_mev"] == edges
    assert peak["counts"] == pytest.approx(expected, rel=1e-13, abs=0)
    assert cumulative["counts"] == pytest.approx([4 * c for c in expected], rel=1e-13, abs=0)
    for row in (peak, cumulative):
        assert row["integral"] == fsum(row["counts"])


@pytest.mark.parametrize(
    "edges",
    [
        (),
        (140.0,),
        (0.0, 150.0),
        (-1.0, 150.0),
        (140.0, 150.0, 150.0),
        (140.0, 160.0, 150.0),
        (140.0, nan, 160.0),
        (140.0, inf),
    ],
)
def test_threshold_transport_rejects_invalid_edges(edges: tuple[float, ...]) -> None:
    row: batch.Row = {"x": (190.1, 190.2), "y": (1.0, 3.0), "mode": "peak"}
    with pytest.raises(ValueError):
        _fold([row], edges, workers=1)
