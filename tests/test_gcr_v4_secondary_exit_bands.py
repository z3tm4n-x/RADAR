"""Numerical controls on explicit exit edges; no full orbital transport."""

from __future__ import annotations

from math import fsum, inf
from pathlib import Path
from types import ModuleType

import pytest

from radar.shielding.proton_al_secondary import _SingleIncidentResponse
from test_gcr_v4_proton_density import archived_sources


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_gcr_v4_secondary_exit_bands

    return check_gcr_v4_secondary_exit_bands


def _analytic(
    e: float, centers: tuple[float, ...], edges: tuple[float, ...]
) -> _SingleIncidentResponse:
    # dN/dx = e*(2*x+3). Exact mass from independent primitive at literal edges.
    assert all(lo < c < hi for c, lo, hi in zip(centers, edges[:-1], edges[1:], strict=True))
    counts = tuple(e * ((b * b + 3 * b) - (a * a + 3 * a)) for a, b in zip(edges, edges[1:]))
    return _SingleIncidentResponse(counts, (e,), (e,), False, 0, 3, False)


def test_nested_direct_folds_conserve_each_analytic_band(runner: ModuleType) -> None:
    weights = {2.0: 3.0, 5.0: 2.0}
    edges = (1.0, 9.0, 25.0)
    nested = runner.split_edges(edges)
    assert nested == (1.0, 3.0, 9.0, 15.0, 25.0)
    original, stats = runner._fold(weights, edges, _analytic)
    children, _ = runner._fold(weights, nested, _analytic)
    assert original == (16 * (108 - 4), 16 * (700 - 108))
    assert original == tuple(fsum(pair) for pair in zip(children[::2], children[1::2], strict=True))
    assert stats["vector_responses"] == 2 and stats["production_depth_samples"] == 6


@pytest.mark.parametrize("edges", [(0.0, 1.0), (1.0, 1.0), (3.0, 1.0), (1.0, inf), (True, 4.0)])
def test_invalid_explicit_bins_are_not_accepted(
    runner: ModuleType, edges: tuple[float, float]
) -> None:
    with pytest.raises(ValueError):
        runner.split_edges(edges)


def test_partial_vector_is_not_published(runner: ModuleType) -> None:
    def short(e: float, c: tuple[float, ...], ed: tuple[float, ...]) -> _SingleIncidentResponse:
        return _SingleIncidentResponse((4.0,), (e,), (e,), True, 0, 0, False)

    with pytest.raises(ValueError, match="response"):
        runner._fold({10.0: 1.0}, (1.0, 3.0, 9.0), short)


def test_real_preflight_matches_standard_incident_and_depth_policy(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "sources", archived_sources)
    r = runner.run(preflight=True)
    assert r["transport_evaluated"] is False
    assert r["source_nodes"] == 321 and r["planned_vector_responses_per_layout"] == 1212
    assert r["planned_energy_exit_cells_total"] == (8 + 16) * 1212
    depths = r["depth_partition_preflight"]
    assert (
        depths["standard161"]
        == depths["standard321"]
        == {"budget_exceeded": True, "extra_knots": 0}
    )
    assert r["incident_panel_class_counts"] == {
        "evaluate": 303,
        "omitted_unsupported": 298,
        "source_zero": 20,
    }
    assert r["split_edges_mev"][::2] == r["band_edges_mev"]
    assert r["normative_export_allowed"] is False
    for lo, hi in zip(r["band_edges_mev"], r["band_edges_mev"][1:]):
        assert 1 <= lo < hi <= r["common_window_mev"][1]


def test_local_mt3_control_changes_only_child_attenuation_flag(runner: ModuleType) -> None:
    r = runner.attenuation_partition_spot()
    assert not r["parent_attenuation_supported"]
    assert r["children_attenuation_supported"] == (True, False)
    assert r["sum_children"] < r["parent"]
    assert r["relative_children_vs_parent"] == pytest.approx(-0.003172231974267857)
    assert abs(r["relative_children_parent_flag_vs_parent"]) < 1e-14
    assert not r["used_for_full_transport"] and not r["orbital_fluence_calculated"]
