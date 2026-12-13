"""End-to-end E.1 selection and Appendix A support, without a network or IRENE."""

from dataclasses import replace

import pytest

from radar.__main__ import _print_ost_erb_coverage, main
from radar.calculation_protocol import calculation_protocol_text
from radar.core.profiles import MethodologyProfile
from radar.core.project import MethodologyConfig, ShieldingConfig
from radar.core.project_snapshot import calculation_config_from_snapshot, calculation_config_snapshot
from radar.core.types import AssessmentMode
from radar.erb.field import ErbFieldLineSample
from radar.erb.model import ErbModelInput, OstErbModel
from radar.erb.trajectory import ErbTimeTrack
from radar.pipelines.erb import calculate_erb_pipeline
from radar.pipelines.execution import build_pipeline_source_models
from radar.project_file import ProjectFile
from radar.project_io import read_project_file
from scripts.check_erb_sampling import SCENARIOS, build_stage4_reference_config
from scripts.check_ost_erb_transport import paired


def _cfg(**kwargs):
    mode = kwargs.pop("assessment_mode", AssessmentMode.CUMULATIVE)
    return replace(build_stage4_reference_config(SCENARIOS["LEO"], mode), **kwargs)


def test_track_is_explicit_and_saved_including_zero(tmp_path):
    original = _cfg()
    legacy = calculation_config_snapshot(original)
    assert not any(key.startswith("ost_erb_") for key in legacy)
    assert calculation_config_from_snapshot(legacy) == original
    assert build_pipeline_source_models(original).erb_model.trajectory is None
    path = tmp_path / "input.json"
    assert main(["init", str(path), "--profile", "ost", "--orbit", "geo",
                 "--inclination-deg", "0", "--launch-year", "2026", "--lifetime-years", "5",
                 "--ost-erb-longitude-deg", "0", "--ost-erb-steps-per-orbit", "1144"]) == 0
    cfg = read_project_file(path).calculation_config
    assert build_pipeline_source_models(cfg).erb_model.trajectory == ErbTimeTrack(0, 1144)
    assert "1144" in calculation_protocol_text(cfg)
    nominal = _cfg(ost_erb_longitude_deg=-10)
    assert nominal.ost_erb_longitude_deg == 350.0
    assert "по формуле Е.1" in calculation_protocol_text(nominal)
    assert calculation_config_from_snapshot(calculation_config_snapshot(nominal)) == nominal
    with pytest.raises(ValueError, match="saved E.1 track"):
        OstErbModel().calculate(ErbModelInput(nominal))


@pytest.mark.parametrize("longitude,steps", [
    (None, 92), (False, None), (float("nan"), 2), (float("inf"), None),
    (0, True), (0, 1), (0, 20001), (0, 2.5),
])
def test_bad_track(longitude, steps):
    with pytest.raises(ValueError):
        _cfg(ost_erb_longitude_deg=longitude, ost_erb_steps_per_orbit=steps)


@pytest.mark.parametrize("profile", [MethodologyProfile.OST_WITH_IRENE_ERB,
                                     MethodologyProfile.OST_WITH_AE8_AP8_ERB,
                                     MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN])
def test_other_belt_models_cannot_silently_discard_track(profile):
    with pytest.raises(ValueError, match="requires the OST ERB model"):
        _cfg(methodology=MethodologyConfig(profile=profile), ost_erb_longitude_deg=0)


@pytest.mark.parametrize("mode,counts", [
    (AssessmentMode.CUMULATIVE, (5, 5, 10)), (AssessmentMode.PEAK, (10, 0, 10)),
])
@pytest.mark.parametrize("track", [True, False])
def test_joint_support_survives_shielding_and_show(monkeypatch, capsys, mode, counts, track):
    cfg = _cfg(assessment_mode=mode, shielding=ShieldingConfig((0.1,)),
               ost_erb_longitude_deg=0 if track else None,
               ost_erb_steps_per_orbit=2 if track else None)
    # Both states, MIN only, no proton shell, no proton shell.
    points = [(2, 1), (1.3, 1.56), (12, 1), (13, 1)] * 5
    samples = tuple(ErbFieldLineSample(shell, b, b, 1., True) for shell, b in points)
    monkeypatch.setattr(OstErbModel, "_field_line_samples", lambda *_: samples)
    model = build_pipeline_source_models(cfg).erb_model
    erb = calculate_erb_pipeline(config=cfg, erb_model=model)
    result = erb.calculation_result
    stages = set()
    for table in result.output_tables:
        md = dict(table.metadata)
        if md.get("particle") != "proton" or "appendix_e_support" not in md:
            continue
        stages.add(md["stage"])
        assert "только вклад" in table.title
        assert md["appendix_e_support"] == "partial_contribution"
        keys = ("full", "partial", "missing")
        assert tuple(int(md[f"track_{k}_intervals" if track else f"appendix_e_{k}_points"])
                     for k in keys) == counts
    assert stages == {"source_model", "shielding", "let_conversion"}
    _print_ost_erb_coverage(ProjectFile.create(cfg, calculation_result=result))
    output = capsys.readouterr().out
    assert output.count("ЕРПЗ ОСТ, протоны: INCOMPLETE") == 1
    assert ("отрезки Е.1" if track else "точки") in output
    with pytest.raises(ValueError):
        erb.production_release_products()


def test_enclosing_local_triples_exhaust_all_appendix_a_support():
    # The predicate is constant between L nodes, and between successive
    # shell B/B0 limits. For a shell shorter than three nodes, only exact
    # B/B0 values are admissible. Check the boundaries as well as open cells.
    def probes(nodes):
        return list(nodes) + [(a + b) / 2 for a, b in zip(nodes, nodes[1:])]

    checked = 0
    for table in OstErbModel()._tables().tables:
        limits = sorted({b for shell in table.shells
                         for b in (shell.b_over_b0 if len(shell.b_over_b0) < 3 else
                                   (shell.b_over_b0[0], shell.b_over_b0[-1]))})
        for b in probes(limits):
            usable = [s.l_shell for s in table.shells
                      if b in s.b_over_b0 or
                      (len(s.b_over_b0) >= 3 and s.b_over_b0[0] < b < s.b_over_b0[-1])]
            for query in probes(table.l_grid):
                any_triple = len(usable) >= 3 and min(usable) < query < max(usable)
                indices = table.bounded_shell_indices(l_shell=query, b_over_b0=b)
                assert bool(indices) == (query in usable or any_triple), (table.name, query, b)
                checked += 1
    assert checked == 10956


def test_transport_verdict_distinguishes_zeros_and_gaps():
    a = dict(x=[1.], y=[1.], edges=[.5, 1.5], integral=1., unit="u", support_complete=True)
    zero = dict(a, y=[0.], integral=0.)
    assert paired(a, a)["below_one_percent"] is True
    assert paired(a, dict(a, support_complete=False))["below_one_percent"] is None
    assert paired(zero, zero)["below_one_percent"] is None
    assert paired(a, zero)["below_one_percent"] is False
    with pytest.raises(ValueError, match="bins changed"):
        paired(a, dict(a, edges=[.5, 2.]))
