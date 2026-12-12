from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from radar.erb.ost_tables import OstErbShell, load_ost_erb_appendix_a_tables
from scripts.check_erb_trara_transfer import (
    AmbiguousRay,
    _compare,
    _holdout,
    _integrals,
    contour,
    gap_coverage,
    main,
    transfer,
)


def test_ray_blends_knots_not_flux_at_fixed_field() -> None:
    # y=2-x and y=6-x have a common ray y=x at x=1 and 3.
    a = np.array([0.0, 1.0, 2.0])
    b = np.array([0.0, 3.0, 6.0])
    out = contour(a, 2 - a, b, 6 - b, 0.25, np.array([0.0, 1.5, 3.0, 3.01]))
    np.testing.assert_allclose(out, [3.0, 1.5, 0.0, np.nan])
    # Left stops with positive flux on y=x; right extends to zero.
    out = contour(a[:2], 2 - a[:2], b, 6 - b, 0.25, np.array([1.5, 1.6]))
    np.testing.assert_allclose(out, [1.5, np.nan])


def test_real_zeros_are_not_missing_and_small_flux_survives() -> None:
    left = OstErbShell(1.0, (1.0, 2.0, 4.0), ((0.25,), (0.0,), (0.0,)))
    right = replace(left, l_shell=3.0)
    q = np.array([1.0, 2.0, 3.0, 4.0, 4.1])
    out = transfer(left, right, 2.0, q, 1.0)
    np.testing.assert_allclose(out[:, 0], [0.25, 0.0, 0.0, 0.0, np.nan])
    zero = replace(left, flux=((0.0,),) * 3)
    mixed = transfer(zero, right, 2.0, q, 1.0)
    np.testing.assert_allclose(mixed[:, 0], [np.sqrt(1.25) - 1, 0.0, 0.0, 0.0, np.nan])
    with pytest.raises(ValueError, match="between"):
        transfer(left, right, 1.0, q, 1.0)


def test_multiple_crossings_withhold_only_affected_threshold() -> None:
    x = np.arange(3.0)
    with pytest.raises(AmbiguousRay):
        contour(x, np.array([5.0, 1.0, 3.0]), x, 3 - x, 0.5, x)
    left = OstErbShell(1.0, (1.0, 2.0, 3.0), ((200.0, 2.0), (2.0, 1.0), (100.0, 0.0)))
    out = transfer(left, replace(left, l_shell=3.0), 2.0, x + 1, 1.0)
    assert np.isnan(out[:, 0]).all()
    np.testing.assert_allclose(out[:, 1], [2.0, 1.0, 0.0])


def test_held_flux_never_enters_estimator() -> None:
    table = load_ost_erb_appendix_a_tables().tables[0]
    i = 3
    held = table.shells[i]
    zeros = replace(held, flux=tuple((0.0,) * len(row) for row in held.flux))
    altered = replace(table, shells=table.shells[:i] + (zeros,) + table.shells[i + 1 :])
    truth, original = _holdout(table, i)
    fake, predictions = _holdout(altered, i)
    assert np.any(truth != fake)
    for k in original:
        np.testing.assert_allclose(predictions[k], original[k])


def test_integral_reference_and_zero_transition() -> None:
    table = next(t for t in load_ost_erb_appendix_a_tables().tables if t.name == "prot_min")
    shell = next(s for s in table.shells if s.l_shell == 3.0)
    rows = np.array([shell.flux[shell.b_over_b0.index(x)] for x in (17.331, 19.064)])
    assert np.all(rows[0] >= rows[1])
    i = table.energies_mev.index(5.0)
    local = _integrals(rows, table.energies_mev)
    linear = _integrals(rows, table.energies_mev, linear=True)
    np.testing.assert_allclose(local[:, i], [196.883774, 397.5])
    assert np.all(linear[0] >= linear[1])
    assert linear[1, i] == 397.5


def test_partial_row_scores_only_observed_cells() -> None:
    pred = np.array([[0.0, 1.0], [2.0, np.nan]])
    stats = _compare(np.array([[2.0, 0.0], [0.0, 0.0]]), pred, np.isfinite(pred), (1.0, 2.0))
    assert stats["l1_pct_by_energy"] == [200.0, None]
    assert stats["whole_rows"] == 1
    assert stats["false_positives"] == 2
    assert stats["missed_positives"] == 1
    assert stats["band_l1_pct"] == pytest.approx(50.0)


def test_leo_gap_and_outside_limits() -> None:
    table = next(t for t in load_ost_erb_appendix_a_tables().tables if t.name == "prot_min")
    coords = np.array(
        [[2.995294513160401, 23.79385361417298], [1.0, 1.0], [3.0, 1.0], [3.0, 200.0]]
    )
    assert gap_coverage(table, coords) == {
        "visits": 4,
        "missing": 3,
        "inside": 1,
        "partial": 0,
        "whole": 1,
    }
    with pytest.raises(ValueError, match="magnetic"):
        gap_coverage(table, np.array([[2.0, np.nan]]))


def test_report_controls_and_paired_support(tmp_path: Path) -> None:
    path = tmp_path / "blind.json"
    main(["--output", str(path), "--orbit", "LEO", "--steps", "2"])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["status"] == "INCOMPLETE"
    assert report["normative_export_allowed"] is False
    controls = report["native_control"]
    assert {k: v["points"] for k, v in controls.items()} == {
        "AE8MAX": 3539,
        "AE8MIN": 3516,
        "AP8MAX": 4282,
        "AP8MIN": 4393,
    }
    assert all(v["max_abs_log10_error"] < 1e-12 for v in controls.values())
    tables = report["tables"]
    assert sum(t["held_rows"] for t in tables.values()) == 1342
    assert sum(t["gaps"]["rows"] for t in tables.values()) == 435
    assert sum(t["gaps"]["available"]["ray_1"]["whole_rows"] for t in tables.values()) == 315
    for name, table in tables.items():
        coverage = report["coverage"]
        assert coverage["tables"][name]["visits"] + coverage["failed_traces"] == 20
        assert table["interior"]["rows"] + table["gaps"]["rows"] == table["held_rows"]
        assert "ost" not in table["gaps"]["paired"]
        for block in (table["gaps"], table["interior"]):
            for group in [block, *block["integrals"].values()]:
                paired = group["paired"]
                assert len({tuple(v["by_energy"]) for v in paired.values()}) == 1
                for key, stats in paired.items():
                    assert stats["cells"] <= group["available"][key]["cells"]
    p = tables["prot_min"]["gaps"]
    assert p["paired"]["ray_1"]["median_l1_pct"] == pytest.approx(53.29, abs=0.01)
    assert p["integrals"]["power"]["paired"]["floor"]["l1_pct_by_energy"][0] == pytest.approx(
        66.3,
        abs=0.1,
    )
    with pytest.raises(FileExistsError):
        main(["--output", str(path)])
