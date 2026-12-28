"""Synthetic full-mission roster, strict read barriers and fixed-window sensitivity."""
from copy import deepcopy
from dataclasses import asdict
import json
from math import fsum
from pathlib import Path

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.core.types import AssessmentMode
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.validation import source_grid_matrix as matrix
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS, build_stage4_reference_config
from scripts import check_secondary_mission45 as check
from scripts import stage4_secondary_batch_operator as batch
from test_proton_grid_sources import _fixture, _write


def _case(guards: bool = False) -> tuple[check.Row, dict[str, str]]:
    data, _ = _fixture()
    plan = matrix.preflight(max_level=4, max_transport_cases=13000, gcr_lag_boundary_grid=guards)
    pins = {"src/radar/data/normative/" + r: check.CATIMA_AL for r in check.RESOURCES}
    data.update(matrix._FLAGS, preflight=plan, implementation_and_input_sha256=pins,
                orbit_policy_held_fixed=True, time_multiplier="none", gcr_lag_boundary_grid=guards)
    template = data["scenarios"].pop()
    if not guards:
        data.pop("gcr_lag_grid_policy")
    for sc, window in zip(STAGE4_REFERENCE_SCENARIOS, plan["orbits"], strict=True):
        cfg = build_stage4_reference_config(sc, AssessmentMode.PEAK)
        case = deepcopy(template)
        case.update(scenario=sc.name, config=json.loads(json.dumps(asdict(cfg))))
        trace = matrix._expected_orbit_parameters(window, "gcr")
        for level in case["levels"]:
            operator = level["orbit_operators"]["gcr"]
            operator["parameters"] = [[k, v] for k, v in trace.items()]
            level["orbit_operators"]["sep"] = deepcopy(operator)
            level["orbit_operators"]["sep"]["parameters"] = [
                [k, v] for k, v in matrix._expected_orbit_parameters(window, "sep").items()
            ]
            for record in level["on_orbit_sources"]:
                s = record["product"]["spectrum"]
                chain = s["transformation_chain"]
                chain[0]["version"] = s["model_reference"]["version"] = OST_GCR_SOURCE_VERSION
                if guards:
                    chain[1]["parameters"].append(["floating_guard_policy", "synthetic"])
                else:
                    chain.pop(1)
                    s["x"] = list(matrix.refine_grid(OUT, level["level"]))
                    s["y"] = [s["y"][0]] * len(s["x"])
                chain[-1]["parameters"] = [
                    [k, trace[k.removeprefix("operator_")] if k.startswith("operator_") else v]
                    for k, v in chain[-1]["parameters"]
                ]
                record.update(integral_unit="cm^-2 s^-1" if s["assessment_mode"] == "peak" else "cm^-2",
                              integral=s["y"][0]*(s["x"][-1]-s["x"][0]))
        data["scenarios"].append(case)
    return data, pins


@pytest.mark.parametrize("guards", [False, True])
def test_roster_and_fixed_endpoints(guards: bool) -> None:
    data, pins = _case(guards)
    rows = check._extract(data, guards, pins)
    assert len(rows) == 12
    assert {r["orbit"] for r in rows} == {"LEO", "GEO", "HEO"}
    assert {r["mode"] for r in rows} == {"peak", "cumulative"}
    assert {r["level"] for r in rows} == {2, 4}
    inputs = check._measures(rows)
    for r in inputs[1::2]:
        edges = log_bin_edges_from_centers(r["x"])
        assert r["window_mev"] == (OUT[0], OUT[-1])
        area = fsum(y*(b-a) for a, b, y in zip(edges[:-1], edges[1:], r["y"], strict=True))
        assert area == pytest.approx((OUT[-1]-OUT[0])*r["y"][1], rel=1e-14)
    assert len({r["window_mev"] for r in inputs[::2]}) == 2


@pytest.mark.parametrize("error", ["pin", "config", "missing", "legacy", "clock", "units", "grid", "orbit"])
def test_bad_provenance_never_reaches_transport(
    error: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, pins = _case()
    case = data["scenarios"][0]
    level = case["levels"][1]
    rec = level["on_orbit_sources"][0]
    if error == "pin":
        data["implementation_and_input_sha256"] = {}
    elif error == "config":
        case["config"]["mission"]["launch_year"] = 2027
    elif error == "missing":
        level["on_orbit_sources"].pop()
    elif error == "legacy":
        level["orbit_operators"]["gcr"]["model_version"] = "appendix_zh_pointwise_access_v2"
    elif error == "clock":
        data["time_multiplier"] = "seconds"
    elif error == "units":
        rec["integral_unit"] = "rad"
    elif error == "grid":
        rec["product"]["spectrum"]["x"][2] += 0.0001
    else:
        data["scenarios"].pop()
    path, pin = _write(tmp_path, data)
    monkeypatch.setattr(matrix, "_pins", lambda: pins)
    monkeypatch.setattr(batch, "job", lambda *a, **k: pytest.fail("unexpected transport"))
    with pytest.raises(ValueError):
        check.build_report(path, pin, "base")
    with pytest.raises(ValueError, match="SHA256"):
        check.build_report(path, "0"*64, "base")


def test_only_one_shared_operator_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, pins = _case()
    path, pin = _write(tmp_path, data)
    monkeypatch.setattr(matrix, "_pins", lambda: pins)
    calls: list[float] = []

    def job(rows: list[check.Row], d: float, *, preflight: bool) -> check.Row:
        calls.append(d)
        assert not preflight and len(rows) == 24
        out = []
        for r in rows:
            value = 99. if r["level"] == 2 else 100.
            out.append(dict(r, unit=r["incident_unit"].split(" MeV")[0], integral=value,
                            edges_mev=log_bin_edges_from_centers(OUT),
                            counts=[value]+[0.]*(len(OUT)-1)))
        return {"rows": out}
    monkeypatch.setattr(batch, "job", job)
    report = check.build_report(path, pin, "base")
    assert calls == [1.] and len(report["comparisons"]) == 12
    assert not report["normative_export_allowed"] and report["status"] == "INCOMPLETE"
    for row in report["comparisons"]:
        assert row["status"] == "FAILED" and row["integral_percent"] == 1.
        assert row["failed_bins"][0]["signed_percent_of_integral"] == -1.


@pytest.mark.parametrize("coarse,fine,status", [(0, 0, "UNSCORED"), (0, 1, "FAILED"),
                                                (1, 0, "FAILED"), (100, 101, "PASSED")])
def test_denominator_and_zero_cases(coarse: float, fine: float, status: str) -> None:
    def entry(v: float) -> check.Row:
        return dict(measure=check.POLICIES[1], edges_mev=log_bin_edges_from_centers(OUT),
                    unit="cm^-2", orbit="LEO", mode="cumulative", integral=v,
                    window_mev=(1., 10.), counts=[v]+[0.]*(len(OUT)-1))
    row = check._comparison(entry(coarse), entry(fine))
    assert row["status"] == status
    if not fine:
        assert row["integral_percent"] is None
    with pytest.raises(ValueError):
        check._comparison(entry(coarse), dict(entry(fine), window_mev=(2., 10.)))
