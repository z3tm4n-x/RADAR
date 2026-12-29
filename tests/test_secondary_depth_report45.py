"""Comparison guards for the paired GCR base-depth and panel-depth controls."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import PROTON_AL_RANGE_RESOURCE
from radar.validation import source_grid_matrix as matrix
from scripts import check_secondary_depth_mission45 as depth
from scripts import check_secondary_gl4_mission45 as gl4
from scripts import check_secondary_mission45 as centre
from scripts import secondary_depth_bisection as halves
from scripts import stage4_secondary_batch_operator as batch
from scripts.stage4_secondary_batch_operator import Row


def _job() -> Row:
    rows: list[Row] = []
    for orbit in ("LEO", "GEO", "HEO"):
        for mode, unit in (("peak", "cm^-2 s^-1"), ("cumulative", "cm^-2")):
            for level in (2, 4):
                value = float(len(rows) + 1)
                rows.append(
                    dict(
                        orbit=orbit,
                        mode=mode,
                        level=level,
                        xy_sha256=f"{orbit}:{mode}:{level}",
                        measure="common_gl4",
                        subdivisions=1,
                        distinct_response_grid=3896,
                        edges_mev=log_bin_edges_from_centers(OUT),
                        unit=unit,
                        native_support_mev=(1.0, 50.0),
                        window_mev=(1.0, 50.0),
                        integral=value,
                        counts=[value] + [0.0] * (len(OUT) - 1),
                    )
                )
    return dict(
        rows=rows,
        shield_g_cm2=1.0,
        depth_budget_exceeded=True,
        depth_crossings=0,
        energies_sha256=depth.ENTRANCE,
        physical_response_calls=3896,
    )


def test_paired_by_orbit_mode_and_level_not_row_order() -> None:
    job = _job()
    before = deepcopy(job["rows"])
    job["rows"].reverse()
    job["rows"][0]["counts"][:2] = [11.0, 1.0]
    comparisons = depth._compare(before, job)
    assert len(comparisons) == 12
    assert all(r["integral_percent"] == 0 for r in comparisons)
    first = comparisons[0]
    assert (first["orbit"], first["mode"], first["level"]) == ("HEO", "cumulative", 4)
    assert first["fine_positive_coarse_zero"] == 1
    assert len(first["failed_bins"]) == 2
    assert first["bin_count_l1_over_fine"] == pytest.approx(2 / 12)


@pytest.mark.parametrize(
    "key",
    [
        "depth_budget_exceeded",
        "depth_crossings",
        "physical_response_calls",
        "energies_sha256",
        "shield_g_cm2",
        "xy_sha256",
        "window_mev",
        "unit",
        "subdivisions",
        "duplicate",
    ],
)
def test_changed_non_depth_parameters_are_rejected(key: str) -> None:
    job = _job()
    before = deepcopy(job["rows"])
    if key == "duplicate":
        job["rows"][0] = job["rows"][1]
    elif key in job:
        job[key] = None
    else:
        job["rows"][0][key] = None
    with pytest.raises(ValueError):
        depth._compare(before, job)


def test_depth_baseline_pinned_and_only_single_gl4_selected(tmp_path: Path) -> None:
    job = _job()
    job["rows"].extend([dict(r, subdivisions=2) for r in job["rows"]])
    job["physical_response_calls"] = 11282
    source = dict(
        job=job,
        schema="radar.stage4.secondary_gl4_mission.v1",
        depth_steps=24,
        scripts_sha256=gl4._scripts(),
        survival_steps=64,
    )
    payload = json.dumps(source).encode()
    path = tmp_path / "gl4.json"
    path.write_bytes(payload)
    pin = sha256(payload).hexdigest()
    rows = depth._baseline(path, pin, {"survival_steps": 64})
    assert len(rows) == 12 and all(row["subdivisions"] == 1 for row in rows)
    with pytest.raises(ValueError, match="SHA256"):
        depth._baseline(path, "0" * 64, {})
    with pytest.raises(ValueError, match="controls"):
        depth._baseline(path, pin, {"survival_steps": 128})


@pytest.fixture
def historical_pins() -> dict[str, str]:
    # The mocked transport represents the 0.09 MeV run, not today's 0.01 MeV table.
    return {
        "src/radar/data/normative/" + name: (
            centre.CATIMA_AL if name == PROTON_AL_RANGE_RESOURCE else sha256(name.encode()).hexdigest()
        )
        for name in centre.RESOURCES
    }


def test_historical_depth_report_rejects_current_stopping_table(tmp_path: Path) -> None:
    pins = matrix._pins()
    assert pins["src/radar/data/normative/" + PROTON_AL_RANGE_RESOURCE] != centre.CATIMA_AL
    with pytest.raises(ValueError, match="Changed stopping table"):
        depth._inputs(tmp_path, "a" * 64, tmp_path, "b" * 64, pins)


@pytest.mark.parametrize("bisect", [False, True])
def test_report_uses_one_depth_refinement_only(
    tmp_path: Path, bisect: bool, historical_pins: dict[str, str],
) -> None:
    job = _job()
    sources = [dict(r, x=(1.0, 50.0), y=(1.0, 2.0)) for r in job["rows"]]
    with (
        patch.object(matrix, "_pins", return_value=historical_pins),
        patch.object(depth, "_baseline", return_value=deepcopy(job["rows"])),
        patch("radar.validation.proton_grid_sources._read_report", return_value={}),
        patch("scripts.check_secondary_mission45._extract", return_value=sources),
        patch.object(batch, "job", return_value=job) as run,
    ):
        report = depth.build_report(tmp_path, "a" * 64, tmp_path, "b" * 64, 1, bisect_panels=bisect)
    run.assert_called_once()
    kwargs = run.call_args.kwargs
    assert report["tables_sha256"][PROTON_AL_RANGE_RESOURCE] == centre.CATIMA_AL
    assert kwargs["depth_steps"] == report["depth_steps"] == (24 if bisect else 48)
    assert report["subdivisions"] == 1 and report["baseline_depth_steps"] == 24
    assert report["depth_panel_subdivisions"] == (2 if bisect else 1)
    if bisect:
        assert kwargs["sampler"].func is halves.sample
    else:
        assert kwargs["sampler"] is batch._serial
    assert len(report["comparisons"]) == 12
    assert report["status"] == "INCOMPLETE" and report["normative_export_allowed"] is False
