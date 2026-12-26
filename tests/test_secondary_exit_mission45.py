"""Step 4.5: nested exit-energy bins at fixed entrance GL4 and base Al depth."""

from math import fsum, sqrt
from typing import cast
from unittest.mock import patch

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.shielding import proton_al_secondary as inner
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts import stage4_secondary_batch_operator as batch
from scripts.stage4_secondary_panel_batch import panel_weights


def test_exit_refinement_preserves_every_original_edge() -> None:
    original = log_bin_edges_from_centers(OUT)
    assert batch.exit_grid(False) == (OUT, original)
    centers, fine = batch.exit_grid(True)
    assert len(centers) == 162 and len(fine) == 163
    assert fine[::2] == original
    for lo, mid, hi in zip(fine[:-1:2], fine[1::2], fine[2::2], strict=True):
        assert lo < mid < hi and mid == sqrt(lo * hi)
    for c, lo, hi in zip(centers, fine[:-1], fine[1:], strict=True):
        assert lo < c < hi and c == sqrt(lo * hi)


def test_real_split_exit_matches_direct_162_bin_transport() -> None:
    rows: list[batch.Row] = [{"x": (40.125, 40.625), "y": (1.0, 3.0), "mode": "cumulative"}]
    coarse = batch.job(rows, 0.1, preflight=False, builder=panel_weights)
    assert coarse == batch.job(rows, 0.1, preflight=False, builder=panel_weights, split_exit=False)
    with patch.object(
        inner,
        "_single_incident_secondary_response",
        wraps=inner._single_incident_secondary_response,
    ) as calls:
        fine = batch.job(rows, 0.1, preflight=False, builder=panel_weights, split_exit=True)

    before, after = coarse["rows"][0], fine["rows"][0]
    centers, edges = batch.exit_grid(True)
    assert before["edges_mev"] == after["edges_mev"][::2]
    assert after["edges_mev"] == edges
    assert coarse["energies_sha256"] == fine["energies_sha256"]
    assert (
        calls.call_count
        == coarse["physical_response_calls"]
        == fine["physical_response_calls"]
        == 4
    )
    for call in calls.call_args_list:
        assert call.kwargs["depth_steps"] == 24
        assert call.kwargs["survival_integration_steps"] == 64
        assert call.kwargs["output_edges_mev"] == edges
        assert call.kwargs["output_centers_mev"] == centers

    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    xs = kernel.nonelastic_cross_section
    assert xs is not None
    weights, _ = panel_weights(rows, 0.1, stop, kernel)
    partition = inner._prepare_exit_depth_partition(
        output_edges_mev=edges,
        thickness_g_cm2=0.1,
        stopping_table=stop,
        kernel=kernel,
        options=inner.DepthCrossingQuadrature(),
    )
    assert (
        coarse["depth_budget_exceeded"]
        == fine["depth_budget_exceeded"]
        == partition.budget_exceeded
    )
    assert coarse["depth_crossings"] == fine["depth_crossings"] == len(partition.knots_g_cm2) == 0
    optical = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=xs
    )
    knots = inner._secondary_incident_energy_knots(kernel=kernel, stopping_table=stop)
    expected: list[list[float]] = [[] for _ in centers]
    for energy, ((index, weight),) in weights.items():
        assert index == 0
        direct = inner._single_incident_secondary_response(
            entrance_energy_mev=energy,
            output_centers_mev=centers,
            output_edges_mev=edges,
            thickness_g_cm2=0.1,
            depth_steps=24,
            survival_integration_steps=64,
            stopping_table=stop,
            kernel=kernel,
            incident_energy_knots=knots,
            exit_depth_knots_g_cm2=partition.knots_g_cm2,
            optical_depth_table=optical,
            reuse_birth_survival_partition=True,
        )
        for column, count in zip(expected, direct.counts, strict=True):
            column.append(weight * count)
    counts = [fsum(column) for column in expected]
    assert after["counts"] == counts
    assert after["integral"] == fsum(counts) > 0
    density = [n / (b - a) for n, a, b in zip(counts, edges[:-1], edges[1:], strict=True)]
    assert after["density_per_mev"] == density
    # Neither halving each count nor copying a constant density into both children.
    assert any(a != b for a, b in zip(counts[::2], counts[1::2], strict=True))
    assert any(a != b for a, b in zip(density[::2], density[1::2], strict=True))


@pytest.mark.parametrize("invalid", [0, 1, 2, 0.0, 1.0, "true", None])
def test_exit_refinement_requires_explicit_boolean(invalid: object) -> None:
    row: batch.Row = {"x": (40.125, 40.625), "y": (1.0, 3.0), "mode": "peak"}
    with pytest.raises(ValueError, match="split_exit"):
        batch.job([row], 0.1, preflight=True, builder=panel_weights, split_exit=cast(bool, invalid))
