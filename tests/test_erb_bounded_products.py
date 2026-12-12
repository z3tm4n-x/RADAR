"""Production E.3 support on real Appendix A rows, independent of orbit propagation."""

import pytest

from radar.core.types import AssessmentMode, Particle, SpectrumCompleteness
from radar.erb.field import ErbFieldLineSample
from radar.erb.model import ErbModelInput, OstErbModel
from radar.erb.output_tables import erb_product_output_tables
from radar.erb.refinement import _flux
from radar.pipelines.erb import calculate_erb_pipeline
from scripts.check_erb_boundaries import SCENARIOS, build_stage4_reference_config


def _fields(*points):
    return tuple(ErbFieldLineSample(shell, b, b, 1.0, True) for shell, b in points)


def _calculate(monkeypatch, *points):
    config = build_stage4_reference_config(SCENARIOS["LEO"], AssessmentMode.CUMULATIVE)
    monkeypatch.setattr(OstErbModel, "_field_line_samples", lambda *_: _fields(*points))
    return OstErbModel().calculate(ErbModelInput(config))


def _status(spectrum):
    return dict(spectrum.transformation_chain[0].parameters)["appendix_e_support"]


@pytest.mark.parametrize("point", [
    (3.197304317096538, 30.661183051918616),
    (3.149373968312318, 28.875446502315047),
])
def test_no_interpolated_false_peak_or_renormalized_time(monkeypatch, point):
    model = OstErbModel()
    table = model._tables().proton_min
    shell, b = point
    assert table.vector(l_shell=shell, b_over_b0=b)[0] > 2.9e6  # historical v3
    assert table.bounded_vector(l_shell=shell, b_over_b0=b) is None
    good = (2.0, 1.0)
    ref = _calculate(monkeypatch, good)
    result = _calculate(monkeypatch, good, point)
    md = dict(result.method_metadata)
    assert md["proton_supported_samples"] == md["proton_no_local_stencil_samples"] == "1"
    assert md["proton_support_complete"] == "false"
    for i, factor in enumerate((0.5, 1.0, 0.5)):
        s = result.spectra[i]
        assert s.y == pytest.approx([v * factor for v in ref.spectra[i].y])
        assert _status(s) == "partial_contribution"
        assert s.completeness is SpectrumCompleteness.INCOMPLETE
        assert any("no enclosing E.3 stencil" in r for r in s.incomplete_reasons)
    assert not any(_flux(_fields(point)[0], model._tables(), 0.5)[1][:10])


def test_adjacent_triple_and_unavailable_differ_from_printed_zero(monkeypatch):
    alt = _calculate(monkeypatch, (9.5, 2.0))
    md = dict(alt.method_metadata)
    assert md["electron_max_alternate_stencil_samples"] == "1"
    assert md["electron_max_support_complete"] == "true"
    peak = alt.spectra[4]
    assert _status(peak) == "covered"
    assert peak.y == OstErbModel()._tables().electron_max.bounded_vector(
        l_shell=9.5, b_over_b0=2.0,
    )
    printed = _calculate(monkeypatch, (11.0, 43.478))
    gap = _calculate(monkeypatch, (11.0, 2.0))
    assert printed.spectra[4].y == gap.spectra[4].y == (0.0,) * 10
    assert _status(printed.spectra[4]) == "covered"
    assert _status(gap.spectra[4]) == "unavailable"
    assert "нет данных" in erb_product_output_tables(gap.products)[4].title
    assert "нет данных" not in erb_product_output_tables(printed.products)[4].title


@pytest.mark.parametrize("state", ["worst", "cycle", "maxofstates"])
def test_peak_uses_its_own_solar_states(monkeypatch, state):
    model = OstErbModel(peak_state=state)
    config = build_stage4_reference_config(SCENARIOS["LEO"], AssessmentMode.CUMULATIVE)
    monkeypatch.setattr(OstErbModel, "_field_line_samples", lambda *_: _fields((1.3, 1.56)))
    result = model.calculate(ErbModelInput(config))
    m, peak, fluence = result.spectra[:3]
    assert _status(m) == _status(fluence) == "partial_contribution"
    assert _status(peak) == ("covered" if state == "worst" else "partial_contribution")
    low = model._tables().proton_min.bounded_vector(l_shell=1.3, b_over_b0=1.56)
    assert low
    assert peak.y == (m.y if state == "cycle" else low)
    assert peak.mission_duration_s is None
    assert any("prot_max" in reason for reason in peak.incomplete_reasons) == (state != "worst")


def test_missing_support_blocks_release_and_survives_shielding(monkeypatch):
    cfg = build_stage4_reference_config(SCENARIOS["LEO"], AssessmentMode.CUMULATIVE)
    monkeypatch.setattr(
        OstErbModel, "_field_line_samples", lambda *_: _fields((2.0, 1.0), (12.0, 1.0)),
    )
    result = calculate_erb_pipeline(config=cfg, erb_model=OstErbModel())
    assert result.shielded_products
    assert {p.spectrum.particle for p in result.shielded_products} == {
        Particle.PROTON, Particle.ELECTRON,
    }
    for p in result.shielded_products:
        assert _status(p.spectrum) == "partial_contribution"
        assert p.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
    with pytest.raises(ValueError):
        result.production_release_products()


def test_peak_only_probes_do_not_turn_unavailable_mean_into_partial(monkeypatch):
    from radar.erb import refinement

    def trace(angles, **kwargs):
        nonlocal count
        count += 1
        # Discovery grid outside AP8 support; later peak probes inside.
        l_shell = 10.0 if count <= 64 else 2.0
        return _fields((l_shell, 1.0))[0]

    count = 0
    monkeypatch.setattr(refinement, "_trace_point", trace)
    config = build_stage4_reference_config(SCENARIOS["LEO"], AssessmentMode.CUMULATIVE)
    model = OstErbModel(
        anomaly_samples=2, node_samples=2,
        refinement=refinement.ErbRefinement(max_rounds=1, max_points=500),
    )
    result = model.calculate(ErbModelInput(config))
    assert count > 64
    assert dict(result.method_metadata)["adaptive_mean_points"] == "64"
    mean, peak, fluence = result.spectra[:3]
    assert not any(mean.y) and any(peak.y)
    assert _status(mean) == _status(fluence) == "unavailable"
    assert _status(peak) == "partial_contribution"
