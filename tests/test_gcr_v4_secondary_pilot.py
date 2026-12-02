"""Fast checks of the pilot's stored counts and one-axis comparison, no transport."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as BASE
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.validation.source_grid_matrix import refine_grid
from radar.validation.report_io import write_new_json_report


@pytest.fixture
def pilot(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_gcr_v4_secondary_pilot

    return check_gcr_v4_secondary_pilot


def _witnesses(pilot: ModuleType) -> tuple[dict[str, Any], dict[str, Any]]:
    total = pilot.ORIGINAL_PANEL_1_INTEGRAL
    counts = [total] + [0.0] * 160
    base = {
        "case": "LEO 400/400 km, 51.6 deg, Kp 3, 2026/5 OST v4, cumulative GCR H",
        "shield_g_cm2": 1.0,
        "input_and_output_nodes": 161,
        "common_window_mev": list(pilot.WINDOW),
        "depth_steps": 24,
        "survival_steps": 64,
        "depth_policy": "shared_legacy",
        "source_xy_sha256": pilot.SOURCE_SHA256,
        "output_edges_mev": list(log_bin_edges_from_centers(refine_grid(BASE, 2))),
        "incident_panel_subdivisions": 1,
        "planned_vector_responses": 944,
        "panel_details": {"response_evaluations": 944},
        "panel_bin_counts_in_common_window_cm_minus2": counts,
        "panel_integral_cm2": total,
        "normative_export_allowed": False,
        "status": "INCOMPLETE",
    }
    finer = deepcopy(base)
    finer.update(
        incident_panel_subdivisions=2,
        planned_vector_responses=1884,
        panel_details={"response_evaluations": 1884},
        panel_bin_counts_in_common_window_cm_minus2=[total * 0.75, total * 0.25] + [0.0] * 159,
    )
    return base, finer


def test_equal_integrals_do_not_mask_bin_redistribution(pilot: ModuleType) -> None:
    a, b = _witnesses(pilot)
    result = pilot.compare_witnesses(a, b)
    assert result["signed_relative_to_panel1"] == 0.0
    assert result["normalized_l1_relative_to_panel1"] == pytest.approx(0.5)
    assert result["zero_positive_transitions"] == 1
    assert result["normative_export_allowed"] is False


def test_plain_and_gzip_witnesses_have_same_data_but_distinct_file_digests(
    pilot: ModuleType, tmp_path: Path
) -> None:
    original, _ = _witnesses(pilot)
    plain, zipped = tmp_path / "panel.json", tmp_path / "panel.json.gz"
    for path in (plain, zipped):
        write_new_json_report(path, original)
        parsed, digest = pilot.read_witness(path)
        assert parsed == original
        assert digest == sha256(path.read_bytes()).hexdigest()
    assert pilot.read_witness(plain)[1] != pilot.read_witness(zipped)[1]


@pytest.mark.parametrize(
    "reason",
    (
        "wrong_grid",
        "both_grids_drift",
        "missing_counts",
        "bad_sum",
        "nan",
        "negative",
        "wrong_depth",
        "wrong_input",
        "short_run",
        "wrong_order",
        "release",
        "old_total",
    ),
)
def test_mismatched_and_partial_witnesses_are_rejected(pilot: ModuleType, reason: str) -> None:
    a, b = _witnesses(pilot)
    if reason == "wrong_grid":
        b["output_edges_mev"][3] *= 1.00001
    elif reason == "both_grids_drift":
        a["output_edges_mev"][3] *= 1.00001
        b["output_edges_mev"][3] *= 1.00001
    elif reason == "missing_counts":
        del a["panel_bin_counts_in_common_window_cm_minus2"]
    elif reason == "bad_sum":
        b["panel_integral_cm2"] += 1
    elif reason == "nan":
        b["panel_bin_counts_in_common_window_cm_minus2"][2] = float("nan")
    elif reason == "negative":
        b["panel_bin_counts_in_common_window_cm_minus2"][2] = -1.0
    elif reason == "wrong_depth":
        b["depth_steps"] = 48
    elif reason == "wrong_input":
        a["source_xy_sha256"] = b["source_xy_sha256"] = "wrong"
    elif reason == "short_run":
        b["panel_details"]["response_evaluations"] -= 1
    elif reason == "wrong_order":
        a, b = b, a
    elif reason == "release":
        b["normative_export_allowed"] = True
    else:
        a["panel_bin_counts_in_common_window_cm_minus2"][0] += 1.0
        a["panel_integral_cm2"] += 1.0
    with pytest.raises(ValueError):
        pilot.compare_witnesses(a, b)
