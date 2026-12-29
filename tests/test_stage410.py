"""Step 4.10 queue mechanics, independent of the installed belt solvers."""

import numpy as np
import pytest

from radar.erb.irbem import map_track
from radar.report_io import write_new_json_report
from scripts import run_stage410 as runner
from scripts.stage410_checks import check_coverage, track_stats
from scripts.stage410_plan import AL_DEPTHS, BASE, CASES, DEPTHS, EXTRA, ORBITS, plan


def test_registered_design_matches_real_cli():
    runner.check_inputs()
    order = plan()["order"]
    assert len(set(ORBITS.values())) == 24
    assert len(BASE) == 96 and len(EXTRA) == 8
    assert len(set(order)) == len(order) == 152
    assert sum(11 * len(c.depths) for c in BASE) == 5280
    for orbit in ORBITS:
        for variant in ("dense", "maps"):
            assert order.index(f"{orbit}_{variant}") >= len(CASES)
    assert CASES["IN1999_9_peak"].expected().irene_fast_group == 2
    assert CASES["ME2000_9_peak"].expected().irene_fast_group == 4
    assert ORBITS["HE90"][:3] == ORBITS["HE270"][:3]


def test_extended_transport_keeps_registered_orbits_and_depths_unchanged():
    assert AL_DEPTHS == (0.01, 0.1, 0.3, 0.5, 1.0, 3.0, 5.0, 7.0, 10.0)
    assert all(c.depths == (0.01, 0.1, 1.0, 3.0, 10.0) for c in BASE)


def test_track_counts_exclude_missing_and_split_exact_boundary():
    track = map_track("test", np.array([-1.2, 1.49, 5.5, 6, 11.5, -1e31]), np.ones(6))
    row = track_stats(track)
    assert row["missing"] == 1 and row["below_1_5"] == 2
    assert (row["below_5_5"], row["at_5_5"], row["above_5_5"]) == (2, 1, 2)
    assert row["ap8_domain"] == 4 and row["ae8_domain"] == 5


def test_roster_does_not_promote_incomplete_or_accept_duplicates():
    case = CASES["LEO_9_cumulative"]
    rows = [
        dict(
            item=i,
            thickness_g_cm2=d,
            table_id=f"{d}_{i}",
            mode=case.mode,
            role="diagnostic_proton_let" if i in (13, 14, 15) else "assessment",
            status="incomplete",
            reason="known limits",
        )
        for d in DEPTHS
        for i in range(6, 17)
    ]
    check_coverage(case, rows)
    assert all(r["status"] == "incomplete" for r in rows)
    for bad in (
        rows[:-1],
        rows[:-1] + rows[:1],
        rows[:-1] + [dict(rows[-1], mode="peak")],
        rows[:-1] + [dict(rows[-1], reason=None)],
    ):
        with pytest.raises(ValueError):
            check_coverage(case, bad)


def test_queue_resumes_and_detects_changed_result(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "pins", lambda: {})
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: type("Disk", (), {"free": 2**40}))
    write_new_json_report(tmp_path / "manifest.json", dict(pins={}, **plan()))
    calls = []

    def fake(cmd, **kwargs):
        key = cmd[cmd.index("--key") + 1]
        calls.append(key)
        p = tmp_path / key / "1"
        for name in ("input.json", "result.json"):
            write_new_json_report(p / name, {})
        write_new_json_report(
            p / "audit.json",
            dict(
                case=key,
                sha256=runner.digest(p / "result.json"),
                input_sha256=runner.digest(p / "input.json"),
                status_counts={"incomplete": 55},
            ),
        )
        return 0

    monkeypatch.setattr(runner.subprocess, "call", fake)
    for _ in range(2):
        runner.queue(tmp_path, 1, limit=1)
    assert calls == plan()["order"][:2]
    state = runner.load(tmp_path / "status.json")
    assert state["state"] == "paused" and state["checks"] == {"incomplete": 110}
    bad = tmp_path / calls[0] / "1" / "result.json"
    bad.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed project"):
        runner.queue(tmp_path, 1, limit=1)
    assert len(calls) == 2
