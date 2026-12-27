"""Verify the domain extension and equal-window comparisons are different."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_static_extension_preserves_common_inputs_and_explains_exit_band() -> None:
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [sys.executable, str(root / "scripts" / "check_gcr_v4_low_energy_support.py")],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")},
        check=True, capture_output=True, text=True,
    )
    report = json.loads(run.stdout)
    assert report["role"] == "static_control_only_not_physical_low_energy_validation"
    # Historical 81 centres, current omnidirectional V.10 and V.13.
    expected = {"H": 0.027638513, "He": 0.058072584, "Si": 0.030278304, "Fe": 0.022345631}
    assert [r["symbol"] for r in report["source"]] == list(expected)
    for row in report["source"]:
        assert row["identical_samples_on_common_nodes"] is True
        assert row["baseline_fluence"] == row["extended_fluence_above_original_threshold"]
        assert row["added_fraction_of_extended"] == pytest.approx(expected[row["symbol"]], abs=2e-9)
        if row["symbol"] == "He":
            assert row["nek_fraction_at_original_threshold"] == pytest.approx(0.987855130, abs=2e-9)
        else:
            assert row["nek_fraction_at_original_threshold"] > 0.999
        assert row["nek_exponent_at_static_wolf_number"] > 1
    he = report["helium_al"]
    assert he["extended_exit_min"] < he["original_exit_min"] < he["first_common_bin_edge"]
    assert 1.0 < he["incident_at_extended_exit_min"] < he["incident_at_original_exit_min"]
    assert he["identical_common_bin_edges"] is True and he["identical_common_bin_averages"] is True
    assert he["independently_integrated_added_exit_band"] == pytest.approx(34_381.204124, rel=1e-10)
    assert he["extended_fluence_above_original_exit_min"] == pytest.approx(
        he["original_native_fluence"], rel=2e-14,
    )
