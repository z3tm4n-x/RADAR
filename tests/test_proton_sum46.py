"""Small independent controls of item 9, no retained mission files required."""

from hashlib import sha256
from pathlib import Path

import pytest

from radar.report_io import write_new_json_report
from scripts import check_proton_sum46 as sums
from scripts.check_mission_project import Row
from scripts.check_proton_sum46 import compare_counts, project_counts


def test_common_proton_window_only_counts_in_band_particles() -> None:
    edges = (1.0, 2.0, 4.0, 5.0)
    # Densities 4 and 2, not counts 8 and 6 on each shorter interval.
    source = project_counts((0.0, 2.0, 5.0), (8.0, 6.0), edges)
    other = project_counts((1.0, 4.0, 6.0), (3.0, 8.0), edges)
    assert source == (4.0, 4.0, 2.0)
    assert other == (1.0, 2.0, 4.0)
    assert sum(source) + sum(other) == 17


@pytest.mark.parametrize("edges", [(0.0, 4.0), (1.0, 3.0), (1.0, 2.0, 5.0), (2.0, 2.0)])
def test_no_extrapolation_or_crossing_native_bins(edges: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        project_counts((1.0, 2.0, 4.0), (1.0, 1.0), edges)


def test_refined_denominator_strict_cut_and_zero_policy() -> None:
    result = compare_counts(
        (99.0, 0.0, 1.0, 0.0), (100.0, 0.0, 0.0, 1.0), (1.0, 2.0, 3.0, 4.0, 5.0)
    )
    assert result["total"]["status"] == "PASSED"
    assert result["total"]["percent"] == pytest.approx(100 / 101)
    assert result["both_zero"] == 1
    assert [r["percent"] for r in result["exceptions"]] == [1.0, None, 100.0]
    assert result["exceptions"][1]["low"] == 3.0
    assert result["exceptions"][1]["absolute"] == 1.0
    zero = compare_counts((0.0,), (0.0,), (1.0, 2.0))
    assert zero["total"]["status"] == "UNSCORED"
    assert zero["worst_bin_pct"] is None


def test_fresh_run_binds_both_reports_gl4_and_input_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One common bin. Different source strengths expose a belt swap or double counting.
    strength = {"gcr": 1.0, "sep": 2.0, "ap8": 3.0, "ap9": 4.0}
    monkeypatch.setattr(sums, "proton_windows", lambda: {s: (1.0, 2.0) for s in strength})
    checks, audit = tmp_path / "checks.json", tmp_path / "audit.json"
    combined: list[Row] = []
    projects: list[Row] = []
    for orbit in ("HEO", "LEO", "GEO"):
        for mode, unit in (("peak", "cm^-2 s^-1"), ("cumulative", "cm^-2")):
            depths = (0.01, 0.1, 1.0, 3.0, 10.0)
            for model in ("8", "9"):
                projects.append(dict(
                    orbit=orbit, mode=mode, model=model, release_allowed=False,
                    rows=[dict(
                        item=9, thickness=d, unit=unit + " MeV^-1", status="incomplete",
                        role="diagnostic_peak_envelope" if mode == "peak" else "assessment",
                        integral=3.0 + strength["ap" + model], sum_positive_bins=1,
                        sum_both_zero_bins=0,
                    ) for d in depths],
                ))
            for source, value in strength.items():
                combined.extend(
                    dict(orbit=orbit, mode=mode, shield_g_cm2=d, source=source, unit=unit,
                         level=level, run=run, counts=[value])
                    for d in depths
                    for level in ((1,) if source.startswith("ap") else (2, 4))
                    for run in ("base", "depth", "exit", "incident")
                )
    write_new_json_report(checks, dict(
        schema="radar.stage45.all_sources_checks.v1", status="INCOMPLETE", time_factor="none",
        normative_export_allowed=False, physical_accuracy_verified=False, combined=combined,
    ))
    pins = dict(checks_sha256=sha256(checks.read_bytes()).hexdigest(),
                gl4_sha256="a"*64, inputs_sha256="b"*64)
    write_new_json_report(audit, dict(
        projects=projects, complete_matrix=True, checks=pins["checks_sha256"],
        gl4=pins["gl4_sha256"], inputs=pins["inputs_sha256"],
    ))
    pins["audit_sha256"] = sha256(audit.read_bytes()).hexdigest()
    report = sums.build_pinned(checks=checks, audit=audit, **pins)
    assert len(report["results"]) == 60
    assert (report["gl4"], report["inputs"]) == ("a"*64, "b"*64)
    assert report["normative_export_allowed"] is False
    for key in pins:
        with pytest.raises(ValueError):
            sums.build_pinned(checks=checks, audit=audit, **(pins | {key: "c"*64}))
