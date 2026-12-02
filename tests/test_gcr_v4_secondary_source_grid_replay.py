from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def replay(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_gcr_v4_secondary_source_grid

    return verify_gcr_v4_secondary_source_grid


def test_one_empty_bin_may_become_occupied_without_changing_total(replay: ModuleType) -> None:
    m = replay.changes([D(4), D(1), D(0)], [D(4), D(0), D(1)])
    assert D(m["signed_relative"]) == 0
    assert D(m["normalized_l1"]) == D("0.4")
    assert m["positive_to_zero"] == m["zero_to_positive"] == 1
    assert m["reference_positive_bins_ge_one_percent"] == 1 and m["index_zero_based"] == 1
    with pytest.raises(ValueError):
        replay.changes([D(0)], [D(1)])


def test_reconstruct_density_on_clipped_window_not_centres(replay: ModuleType) -> None:
    edges = [D(1), D(3), D(7)]
    window = (D(2), D("4.5"))
    output = {"ordinate_per_mev": [2, 4], "counts_cm_minus2": [2, 6], "integral_cm_minus2": 8}
    assert replay._counts(output, edges, window) == [D(2), D(6)]
    with pytest.raises(ValueError):
        replay._counts({**output, "counts_cm_minus2": [3, 5]}, edges, window)
    with pytest.raises(ValueError):
        replay._counts({**output, "integral_cm_minus2": 0}, edges, window)


def test_bridge_separates_partition_from_source_and_checks_fine_identity(
    replay: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep only the cross-experiment logic here; the real prior pair has its
    # own pinned-input validation and regression tests in the pilot.
    monkeypatch.setattr(replay, "compare_witnesses", lambda a, b: None)
    names = ("coarse_161", "fine_321", "coarse_linear_on_321")
    grids = [[1.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]
    values = [[1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 1.0]]
    digests = {
        name: sha256(json.dumps((xs, ys), separators=(",", ":")).encode()).hexdigest()
        for name, xs, ys in zip(names, grids, values, strict=True)
    }
    monkeypatch.setattr(replay, "SOURCE_DIGESTS", digests)
    case = dict(
        case="toy",
        shield_g_cm2=1.0,
        depth_steps=24,
        survival_steps=64,
        depth_policy="shared_legacy",
        incident_panel_subdivisions=1,
        common_window_mev=[1.0, 3.0],
        output_edges_mev=[1.0, 2.0, 3.0],
    )
    monkeypatch.setattr(replay, "SETTINGS", {"case": "toy"})
    monkeypatch.setattr(replay, "EDGE_SHA256", sha256(b"[1.0,2.0,3.0]").hexdigest())
    key = "panel_bin_counts_in_common_window_cm_minus2"
    prior, doubled = {**case, key: [2.0, 1.0]}, {**case, key: [1.0, 3.0]}
    sources = {
        n: dict(x_mev=x, y_per_mev=y, xy_sha256=digests[n])
        for n, x, y in zip(names, grids, values, strict=True)
    }
    fresh = {
        **case,
        "schema": "radar.gcr-v4-secondary-source-grid.v1",
        "status": "INCOMPLETE",
        "transport_evaluated": True,
        "normative_export_allowed": False,
        "physical_accuracy_verified": False,
        "output_centers_mev": grids[0],
        "sources": sources,
        "outputs": {
            n: dict(
                ordinate_per_mev=v,
                counts_cm_minus2=v,
                integral_cm_minus2=sum(v),
                unit="cm^-2 MeV^-1",
            )
            for n, v in zip(names, ([1.0, 3.0], [2.0, 2.0], [1.0, 3.0]), strict=True)
        },
        "diagnostics": dict(
            planned_response_evaluations=1212,
            response_evaluations=1212,
            source_count=3,
            status="INCOMPLETE",
            normative_export_allowed=False,
            depth_partition_strategy="shared_legacy",
        ),
    }
    checked = replay.reconcile(fresh, (prior, doubled))
    assert (
        replay.reconcile(fresh)["source_161_to_321_common_panels"]
        == checked["source_161_to_321_common_panels"]
    )
    assert D(checked["original_panels_to_common_same_source"]["candidate_integral"]) == 4
    assert D(checked["doubled_panels_to_common_same_source"]["normalized_l1"]) == 0
    assert D(checked["source_161_to_321_common_panels"]["signed_relative"]) == 0
    assert D(checked["source_161_to_321_common_panels"]["normalized_l1"]) == D(".5")
    assert D(checked["redundant_knots_common_panels"]["normalized_l1"]) == 0
    sources["fine_321"]["y_per_mev"] = [1.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="fine_321"):
        replay.reconcile(fresh)
