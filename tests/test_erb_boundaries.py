"""Cross-check the E.1/E.3 diagnostic against the bounded v4 reducer."""

import json
from pathlib import Path

import pytest

from radar.erb.field import ErbFieldLineSample
from radar.erb.model import OstErbModel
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
