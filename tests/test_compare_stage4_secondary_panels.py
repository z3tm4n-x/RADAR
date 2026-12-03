import copy
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
        return import_module("compare_stage4_secondary_panels")


def fixture(t: ModuleType, is_gl4: bool) -> dict[str, Any]:
    jobs = []
    for d in t.SHIELDS:
        rows = []
        for o, s, m, n in sorted(t.ROSTER):
            e = t.EDGES
            q = "cm^-2 s^-1" if m == "peak" else "cm^-2"
            val = float((1 if s == "erb" else n) * d)
            # Fixture exercises zeros, unbalanced positive integrals, and shape changes.
            counts = ([val, val] if is_gl4 else [val, 0.]) + [0.]*(len(e)-3)
            rows.append({"orbit":o, "source":s, "mode":m, "level":n, "shield_g_cm2":d, "time_factor":"none",
                         "incident_unit":q+" MeV^-1", "unit":q, "edges_mev":e, "version":t.VERSIONS[s],
                         "xy_sha256":f"{o}:{s}:{m}:{0 if s == 'erb' else n}", "counts":counts,
                         "density_per_mev":[v/(b-a) for v,a,b in zip(counts,e[:-1],e[1:],strict=True)],
                         "integral":sum(counts), "status":"INCOMPLETE" if d else "zero_shield_secondary_identity"})
        jobs.append({"rows":rows, "shield_g_cm2":d, "physical_response_calls":int(d>0),
                     "planned_distinct_responses":int(d>0), "depth_crossings":0, "depth_budget_exceeded":False})
    return {"schema":f"radar.stage4.secondary_{'common_gl4' if is_gl4 else 'centre'}_batch.v1",
            "preflight":False, "status":"INCOMPLETE", "normative_export_allowed":False, "physical_accuracy_verified":False,
            "source_grid_levels":[2,4], "output_centres_mev":list(t.OUT), "depth_steps":24, "survival_steps":64,
            "mt3_policy":"legacy_complete_mapped_output_bin_or_unity", "source_extrapolation":False,
            "time_factor":"none", "outer_gl4_convergence_verified":False, "jobs":jobs}


def test_full_roster_and_strict_joins(tool: ModuleType) -> None:
    a, b = fixture(tool, False), fixture(tool, True)
    expected = {(r["orbit"],r["source"],r["mode"],r["level"]):r["xy_sha256"] for r in a["jobs"][0]["rows"]}
    rows = tool.compare(a,b,expected)
    assert len(rows) == 108
    r = next(r for r in rows if r["source"] == "gcr" and r["shield_g_cm2"] == 10.)
    assert r["centre_vs_gl4_level4"]["count_l1_over_fine"] == .5
    assert r["centre_vs_gl4_level4"]["shape_total_variation"] == .5
    assert r["gl4_level2_vs_level4"]["count_l1_over_fine"] == .5
    assert r["gl4_level2_vs_level4"]["shape_total_variation"] == 0.
    by = tool.summary(rows)
    assert by["erb"]["gl4_level2_vs_level4"]["abs_integral_difference_over_fine"]["maximum"] == 0.
    assert by["sep"]["centre_vs_gl4_level4"]["states"] == {"zero_shield_identity":6, "both_positive":30}
    for k,v in (("unit","arbitrary"),("version","v3"),("edges_mev",tool.EDGES[1:]),("xy_sha256","other")):
        index = 0
        row = b["jobs"][0]["rows"][index]
        old = row[k]
        row[k] = v
        with pytest.raises(ValueError):
            tool.compare(a,b,expected)
        row[k] = old
    bad = copy.copy(b)
    bad["jobs"] = b["jobs"][:-1]
    with pytest.raises(ValueError,match="Missing shield"):
        tool.compare(a,bad,expected)
    b["jobs"][2]["rows"].pop()
    with pytest.raises(ValueError,match="Missing source"):
        tool.compare(a,b,expected)


def test_zeros_are_not_convergence_or_shape(tool: ModuleType) -> None:
    for a,b,state in ((0.,0.,"both_represented_outputs_zero"),(1.,0.,"only_second_zero"),(0.,2.,"only_first_zero")):
        metrics = tool.discrepancy([a],[b],1.)
        assert metrics["state"] == state and metrics["shape_total_variation"] is None
        assert metrics["count_l1_over_fine"] == (1. if b else None)
    with pytest.raises(ValueError,match="zero shield"):
        tool.discrepancy([1.],[0.],0.)
