"""Sparse secondary-survival control, independent of archived orbital sources."""

from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.validation.secondary_mt3_partition import ProtonTransportTables


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return import_module("stage4_secondary_mt3_matrix_delta")


def test_conservative_residual_geometry_and_contact(tool: ModuleType) -> None:
    # Identity range function; MT3 to 10, all positive emitted spectra end at 8.
    stop = SimpleNamespace(energy_mev=(0.1, 100.0), range_at_energy=lambda e: e)
    edges = (1.0, 4.0, 7.0, 9.0, 12.0, 16.0)
    assert tool.affected_bins(edges, 0.0, stop, 8.0, 10.0) == {}
    assert tool.affected_bins(edges, 1.0, stop, 8.0, 10.0) == {}  # mere touch in bin [7,9]
    assert tool.affected_bins(edges, 3.0, stop, 8.0, 10.0) == {}  # [4,7] also merely touches
    assert tool.affected_bins(edges, 5.0, stop, 8.0, 10.0) == {1: (3.0, 4.0)}
    for bad in ((), (10.0, 1.0), (1.0, 9.0, 8.0, 12.0)):
        with pytest.raises(ValueError, match="grid"):
            tool.affected_bins(bad, 5.0, stop, 8.0, 10.0)
    with pytest.raises(ValueError, match="optimization"):
        tool.affected_bins(edges, 5.0, stop, 11.0, 10.0)


def test_incident_cut_keeps_interpolation_from_next_pdf(tool: ModuleType) -> None:
    pdf = SimpleNamespace(
        emitted_energy_mev_by_incident=((1.0, 2.0), (1.0, 3.0), (1.0, 12.0)),
        pdf_incident_energy_mev=(5.0, 7.0, 13.0),
    )
    k = SimpleNamespace(products=(pdf,))
    assert tool.earliest_incident(k, 10.0) == 7.0
    assert tool.earliest_incident(k, 15.0) == float("inf")


def test_actual_domain_and_sparse_witness_matches_unscreened_81_bins(tool: ModuleType) -> None:
    t = ProtonTransportTables.load()
    k, stop = t.secondary_proton_kernel, t.proton_al_range
    assert tool.support(t) == (185.8433, 200.0)
    edges = log_bin_edges_from_centers(tool.OUT)
    inner = tool.inner
    optical = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=k.nonelastic_cross_section
    )
    knots = inner._secondary_incident_energy_knots(kernel=k, stopping_table=stop)
    for d, indices in ((0.01, {37}), (0.1, {37}), (1.0, {37}), (3.0, {37}), (10.0, {36, 37})):
        wins = tool.affected_bins(edges, d, stop, *tool.support(t))
        assert set(wins) == indices
    d, e = 10.0, 199.0
    wins = tool.affected_bins(edges, d, stop, *tool.support(t))
    extra = inner._prepare_exit_depth_partition(
        output_edges_mev=edges,
        thickness_g_cm2=d,
        stopping_table=stop,
        kernel=k,
        options=inner.DepthCrossingQuadrature(),
    ).knots_g_cm2
    cutoff = tool.earliest_incident(k, edges[36])
    assert 0 < cutoff < e
    assert tool.response(t, d, 2.0, edges, wins, cutoff, optical, knots, extra) == {
        36: 0.0,
        37: 0.0,
    }
    change = tool.response(t, d, e, edges, wins, cutoff, optical, knots, extra)
    witness = tool.check_vector(t, d, e, change, edges, optical, knots, extra)
    assert [i for i, v in enumerate(witness["delta_from_full_calls"]) if v != 0.0] == [36, 37]
    # CATIMA CSDA (100 steps/decade); independently checked above against
    # the unscreened difference of both full 81-bin response evaluations.
    assert change[36] == pytest.approx(-1.418596884e-6, rel=1e-6, abs=0.0) and change[37] < 0.0
