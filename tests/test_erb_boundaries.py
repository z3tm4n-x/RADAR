"""Cross-check the E.1/E.3 diagnostic against the bounded v4 reducer."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from radar.erb.field import ErbFieldLineSample
from radar.erb.model import OstErbModel
from radar.erb.ost_tables import OstErbShell
from scripts import check_erb_boundaries as check


def test_audit_matches_v4_for_partial_support_and_failed_trace() -> None:
    model = OstErbModel()
    tables = model._tables()
    points = [(1.3, 1.56), None, (1.333038, 1.567019), (2.03, 1.04)]
    fraction, seconds = 0.35, 101
    result = check.audit_points(points, model, fraction_max=fraction, seconds=seconds)
    fields = tuple(ErbFieldLineSample(*(p or (0, 0)), 1, 1, p is not None) for p in points)
    assert result["invalid"] == 1
    for low, high, worst in ((tables.proton_min, tables.proton_max, tables.proton_min),
                             (tables.electron_min, tables.electron_max, tables.electron_max)):
        mean, peak = model._uniform_fluxes(
            minimum_table=low, maximum_table=high, worst_table=worst,
            field_line_samples=fields, fraction_max=fraction,
        )
        supported = result["supported"]
        assert supported[low.particle.value + " maximum_flux"]["y"] == pytest.approx(peak)
        assert supported[low.particle.value + " mission_fluence"]["y"] == pytest.approx(
            [x * seconds for x in mean]
        )
    for row in result["coverage"].values():
        assert sum(row[k] for k in ("below_l", "above_l", "no_local_stencil", "used")) == 3


def test_partial_state_keeps_full_duration_without_rescaling_peak() -> None:
    # Only prot_min covers 1.56 at L=1.3. Neither covers the second sample.
    model = OstErbModel()
    points = [(1.3, 1.56), (1.333038, 1.567019)]
    y = model._tables().proton_min.bounded_vector(l_shell=1.3, b_over_b0=1.56)
    assert y is not None and all(x > 0 for x in y)
    for seconds in (2, 20):
        r = check.audit_points(points, model, fraction_max=0.25, seconds=seconds)
        assert r["coverage"]["prot_max"]["used"] == 0
        assert r["supported"]["proton maximum_flux"]["y"] == list(y)
        assert r["supported"]["proton mission_fluence"]["y"] == pytest.approx(
            [x * 0.75 * seconds / 2 for x in y]
        )
    only_max = check.audit_points(points, model, fraction_max=1, seconds=20)
    assert only_max["supported"]["proton mission_fluence"] is None


def test_report_distinguishes_printed_zero_from_no_available_sample() -> None:
    r = check.audit_points([(11.0, 43.478)], OstErbModel(), fraction_max=1, seconds=1)
    assert r["supported"]["electron maximum_flux"]["y"] == [0] * 10
    assert r["supported"]["proton maximum_flux"] is None
    assert r["sensitivity_vs_v3"]["proton maximum_flux"] is None
    assert r["sensitivity_vs_v3"]["electron maximum_flux"]["integral_percent"] is None


def test_identical_partial_values_do_not_certify_convergence() -> None:
    r = check.audit_points(
        [(2.0, 1.0), (12.0, 1.0), None], OstErbModel(), fraction_max=0.5, seconds=1,
    )
    assert not r["all_tables_supported"]
    for diff in r["sensitivity_vs_v3"].values():
        assert diff["integral_percent"] == pytest.approx(0, abs=1e-10)
        assert "below_one_percent" not in diff


def test_paired_report_separates_phase_resolution_and_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    assert [check._steps(name) for name in ("LEO", "GEO", "HEO")] == [92, 572, 360]
    monkeypatch.setattr(check, "_steps", lambda name: 2)
    field = ErbFieldLineSample(9.5, 2.0, 2, 1, True)
    monkeypatch.setattr(OstErbModel, "_field_line_samples", lambda self, inputs: (field,) * 1728)
    monkeypatch.setattr(check, "ost_l_shell_b_over_b0_for_orbit", lambda pts, c: (field,) * len(pts))
    out = tmp_path / "report.json"
    args = ["--output", str(out), "--orbit", "HEO"]
    check.main(args)
    data = json.loads(out.read_bytes())
    assert data["status"] == "INCOMPLETE" and not data["normative_export_allowed"]
    case = data["cases"]["HEO"]
    assert len(case["runs"]) == 6 and len(case["comparisons"]) == 5
    assert case["runs"]["track_4_0"]["coverage"]["elec_max"]["alternate"] == 40
    assert case["runs"]["track_2_90"]["samples"] == 20
    assert "grid_vs_track_4_0" in case["comparisons"]
    for pair in case["comparisons"].values():
        assert set(pair) == {"v3", "supported"}
    with pytest.raises(SystemExit):
        check.main(args)


def test_missing_third_shell_is_not_the_same_as_a_geometric_gap() -> None:
    def row(level, top):
        return OstErbShell(level, (1., 1.5, top), ((0.,),) * 3)

    # At (2.5, 2.4) the nearer L=2 is too short. Only (1, 3, 4)
    # brackets the position; at B/B0=3.1 not even that triple exists.
    table = replace(
        OstErbModel()._tables().electron_min, energies_mev=(1.,),
        shells=(row(1, 3), row(2, 2), row(3, 3), row(4, 3)),
    )
    labels, other = check._gap_labels(table, np.array([
        [2.5, 2.4], [2.5, 3.1], [1., 3.], [2.5, 2.], [0.9, 1.], [5., 1.],
    ]))
    assert labels.tolist() == [
        "inside_strip", "beyond_strip", "covered", "covered", "below_l", "above_l",
    ]
    assert other.tolist() == [True, False, False, False, False, False]

    # Actual LEO midpoint 10883 of 11200: A.2.1, pp. 55–56.
    actual = OstErbModel()._tables().proton_min
    labels, other = check._gap_labels(actual, np.array([[2.995294513160401, 23.79385361417298]]))
    assert labels.tolist() == ["inside_strip_high"] and not other.any()


def test_gap_audit_separates_states_failed_traces_and_map_domain() -> None:
    data = check.audit_map_gaps([(1.3, 1.56), (1.5, 1.), (2., 1.), (0.9, 1.), None])
    assert data["samples"] == 5 and data["failed_traces"] == 1
    for cell in data["tables"].values():
        assert cell["outside_map_limits"] == 1
        assert sum(g["points"] for g in cell["groups"].values()) == 4
        assert sum(g["map_points"] for g in cell["groups"].values()) == 3
        shares = [g["map_share_percent"][0] for g in cell["groups"].values() if g["map_points"]]
        assert sum(shares) == pytest.approx(100.)
        missing = sum(group["map_share_percent"][0] for name, group in cell["groups"].items()
                      if not name.startswith("covered") and group["map_points"])
        assert cell["map_share_outside_ost_percent"][0] == pytest.approx(missing)
    low = data["tables"]["prot_min"]["groups"]
    high = data["tables"]["prot_max"]["groups"]
    assert low["covered_low"]["points"] == 2 and high["covered_low"]["points"] == 1
    assert low["covered_high"]["points"] == high["covered_high"]["points"] == 1
    assert low["below_l_low"]["map_points"] == 0
    assert low["below_l_low"]["map_share_percent"] == [None] * 9
    metric = "map_share_outside_ost_at_l_le_1_5_percent"
    assert data["tables"]["prot_max"][metric] == data["tables"]["prot_max"]["map_share_outside_ost_percent"]
    assert data["tables"]["elec_min"][metric] is None
    beyond = check.audit_map_gaps([(6.7, 1.)])["tables"]["prot_min"]
    assert beyond["positive_beyond_last_ap8_row"] == 1
    assert beyond["map_share_beyond_last_ap8_row_percent"][0] == 100
    failed = check.audit_map_gaps([None])
    assert all(not t["groups"] for t in failed["tables"].values())
    assert failed["tables"]["prot_min"]["map_share_outside_ost_percent"] == [None] * 9
    for bad in ([], [(1.2, 0.9)], [(np.nan, 1.)]):
        with pytest.raises(ValueError):
            check.audit_map_gaps(bad)


def test_gap_report_is_never_an_ost_fill_or_release(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(check, "ost_l_shell_b_over_b0", lambda p, coefficients:
                        ErbFieldLineSample(2., 1., 1., 1., True))
    out = tmp_path / "test.json"
    args = ["--output", str(out), "--map-gaps", "2"]
    with pytest.raises(SystemExit):
        check.main(args)
    args += ["--orbit", "LEO"]
    check.main(args)
    report = json.loads(out.read_bytes())
    assert not report["normative_export_allowed"] and report["status"] == "INCOMPLETE"
    assert report["samples"] == 20
    assert report["tables"]["prot_min"]["map"] == "AP8MIN"
    assert report["tables"]["elec_max"]["map"] == "AE8MAX"
    assert "spectra" not in report
    with pytest.raises(SystemExit):
        check.main(args)


def test_gap_shares_reject_reversed_bands_and_zero_totals(monkeypatch) -> None:
    table = OstErbModel()._tables().proton_min
    maps = check.load_ae8_ap8_radbelt_maps()
    coords = np.array([[1.5, 1.], [2., 1.]])
    with pytest.raises(ValueError, match="AP8MIN"):
        check._map_partition(table, maps["AP8MAX"], coords)

    def logs(self, *, l_shell, b_over_b0, energies_mev):
        # Integral at the first threshold rises to the last on one sample.
        # The second band has zero width in flux, not in energy.
        return (0. if l_shell == 1.5 else 3., 1., *([2.] * 7), 1.)

    monkeypatch.setattr(check.RadbeltAscMap, "log_integral_flux_gt_e", logs)
    result = check._map_partition(table, maps["AP8MIN"], coords)
    assert result["inverted_bands"] == [1, *([0] * 8)]
    for group in result["groups"].values():
        assert group["map_share_percent"] == [None, None, *([50.] * 7)]
