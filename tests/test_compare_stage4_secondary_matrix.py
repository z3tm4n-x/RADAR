from importlib import import_module
from pathlib import Path

import pytest


def test_shape_and_count_are_not_interchangeable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    metrics = import_module("compare_stage4_secondary_matrix").metrics
    change = metrics([1.0, 0.0], [0.0, 1.0])
    assert change["abs_integral_difference_over_fine"] == 0.0
    assert change["count_l1_over_fine"] == 2.0 and change["shape_total_variation"] == 1.0
    assert change["new_positive_bins"] == change["lost_positive_bins"] == 1
    change = metrics([3.0, 1.0], [6.0, 2.0])
    assert (
        change["abs_integral_difference_over_fine"] == 0.5
        and change["shape_total_variation"] == 0.0
    )
    assert metrics([0.0], [0.0])["abs_integral_difference_over_fine"] is None
    assert metrics([0.0], [1.0])["shape_total_variation"] is None
    with pytest.raises(ValueError):
        metrics([1.0], [-0.1])


@pytest.mark.parametrize(
    "changed",
    [
        {"depth_steps": 48},
        {"survival_steps": 16},
        {"mt3_policy": "already_split"},
        {"preflight": True},
    ],
)
def test_do_not_transfer_delta_to_another_kernel(
    monkeypatch: pytest.MonkeyPatch, changed: dict[str, object]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    original = {
        "schema": "radar.stage4.secondary_centre_batch.v1",
        "preflight": False,
        "status": "INCOMPLETE",
        "physical_accuracy_verified": False,
        "mt3_policy": "legacy_complete_mapped_output_bin_or_unity",
        "depth_steps": 24,
        "survival_steps": 64,
        **changed,
    }
    with pytest.raises(ValueError, match="Wrong policies"):
        import_module("compare_stage4_secondary_matrix").compare(original, {})
