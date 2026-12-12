"""AE8/AP8 trace coverage is not map support or physical qualification."""

from dataclasses import replace
from math import nan

import pytest

from radar.core.profiles import MethodologyProfile
from radar.core.types import AssessmentMode, SpectrumCompleteness
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.field import ErbFieldLineSample
from radar.erb.model import AE8_AP8_COORDINATE_REASON, Ae8Ap8ErbModel, ErbModelInput
from radar.erb.output_tables import erb_product_output_tables
from radar.pipelines.erb import calculate_erb_pipeline
from scripts.check_erb_boundaries import SCENARIOS, build_stage4_reference_config


def _config(mode=AssessmentMode.CUMULATIVE):
    c = build_stage4_reference_config(SCENARIOS["LEO"], mode)
    return replace(
        c, shielding=replace(c.shielding, thicknesses_g_cm2=(0.1,)),
        methodology=replace(c.methodology, profile=MethodologyProfile.OST_WITH_AE8_AP8_ERB),
    )


GOOD = ErbFieldLineSample(2.0, 1.0, 3900.0, 3900.0, True)
BAD = ErbFieldLineSample(nan, nan, nan, nan, False, incomplete_reasons=("trace failed",))


def _calculate(monkeypatch, samples, state="worst"):
    monkeypatch.setattr(Ae8Ap8ErbModel, "_field_line_samples", lambda *_: samples)
    return Ae8Ap8ErbModel(peak_state=state).calculate(ErbModelInput(_config()))


@pytest.mark.parametrize("valid", [0, 1, 3, 4])
@pytest.mark.parametrize("state", ["worst", "cycle", "maxofstates"])
def test_failed_samples_do_not_donate_their_time_or_scale_peaks(monkeypatch, valid, state):
    ref = _calculate(monkeypatch, (GOOD,), state)
    result = _calculate(monkeypatch, (BAD,) * (4 - valid) + (GOOD,) * valid, state)
    meta = dict(result.method_metadata)
    assert meta["radbelt_mean_denominator"] == meta["radbelt_total_samples"] == "4"
    assert meta["radbelt_valid_samples"] == str(valid)
    assert meta["radbelt_invalid_samples"] == str(4 - valid)
    status = {0: "unavailable", 4: "covered"}.get(valid, "partial_contribution")
    assert meta["radbelt_trace_support"] == status
    tables = erb_product_output_tables(result.products)
    for i, original in enumerate(ref.spectra):
        s = result.spectra[i]
        peak = i % 3 == 1
        factor = float(valid > 0) if peak else valid / 4
        assert any(original.y)
        assert s.y == pytest.approx([v * factor for v in original.y], rel=1e-12, abs=0)
        if peak:
            assert s.mission_duration_s is None
        if i % 3 == 2:
            seconds = _config().mission.lifetime_years * ERB_SECONDS_PER_YEAR
            assert s.y == tuple(v * seconds for v in result.spectra[i - 2].y)
        assert s.completeness is SpectrumCompleteness.INCOMPLETE
        assert AE8_AP8_COORDINATE_REASON in s.incomplete_reasons
        assert s.incomplete_reasons.count("trace failed") == int(valid < 4)
        assert dict(s.transformation_chain[0].parameters)["radbelt_trace_support"] == status
        assert dict(tables[i].metadata)["radbelt_trace_support"] == status
        assert ("нет успешных трасс" in tables[i].title) == (valid == 0)
    for a, b in zip(result.integral_spectra, ref.integral_spectra, strict=True):
        assert a.integral_flux_gt_e == pytest.approx(
            [x * valid / 4 for x in b.integral_flux_gt_e], rel=1e-11, abs=0,
        )
        assert ("unavailable" in a.label) == (valid == 0)


def test_l_cap_is_separate_from_trace_success_and_map_zero(monkeypatch):
    far = ErbFieldLineSample(16, 1, 7.61, 7.61, True)
    failed_far = replace(BAD, trace_end_b_nt=0.1)
    failed_near = replace(BAD, trace_end_b_nt=10.0)
    result = _calculate(monkeypatch, (far, failed_far, failed_near, BAD))
    md = dict(result.method_metadata)
    assert md["radbelt_traced_at_or_above_cap"] == md["radbelt_failed_at_or_above_cap"] == "1"
    assert md["radbelt_invalid_samples"] == "3"
    assert md["radbelt_trace_support"] == "partial_contribution"
    assert all(not any(s.y) for s in result.spectra)
    traced = _calculate(monkeypatch, (far,))
    assert dict(traced.method_metadata)["radbelt_trace_support"] == "covered"
    assert all(not any(s.y) and s.incomplete_reasons for s in traced.spectra)
    with pytest.raises(ValueError, match="non-empty"):
        _calculate(monkeypatch, ())


@pytest.mark.parametrize("mode", [AssessmentMode.PEAK, AssessmentMode.CUMULATIVE])
def test_trace_warning_survives_transport(monkeypatch, mode):
    monkeypatch.setattr(Ae8Ap8ErbModel, "_field_line_samples", lambda *_: (GOOD, BAD))
    result = calculate_erb_pipeline(config=_config(mode), erb_model=Ae8Ap8ErbModel())
    assert result.shielded_products
    for p in result.shielded_products:
        assert p.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
        assert "trace failed" in p.spectrum.incomplete_reasons
    for t in result.calculation_result.output_tables:
        md = dict(t.metadata)
        assert md["radbelt_trace_support"] == "partial_contribution"
        assert "appendix_e_support" not in md
        if md.get("component") != "proton_let_diagnostic":
            assert "успешных трасс 1 из 2" in t.title
    with pytest.raises(ValueError):
        result.production_release_products()
