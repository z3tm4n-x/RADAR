"""Archived OST: a D.2.6 branch change can alter E.3 support, not just L and B."""

from dataclasses import replace
from math import nextafter

import pytest

from radar.core.types import AssessmentMode, Particle, SpectrumCompleteness
from radar.erb import field
from radar.erb.model import OstErbModel
from radar.erb.resources import load_igrf14_coefficients
from radar.pipelines.erb import calculate_erb_pipeline
from radar.validation.erb_magnetic_boundary import _inverse_geometry
from scripts.check_erb_boundaries import SCENARIOS, build_stage4_reference_config


@pytest.mark.parametrize("mode", [AssessmentMode.PEAK, AssessmentMode.CUMULATIVE])
def test_d26_junction_preserves_particle_specific_gap_behind_al(monkeypatch, mode):
    # Pin only the pilot L to avoid platform-dependent rounding of the rotation.
    # The field trace, dipole B/B0, Appendix A tables and Al transport are real.
    point = _inverse_geometry(5.5, 62.0, 0.9)
    dipole = field.shifted_dipole_l_shell_b_over_b0(point)
    assert dipole.l_shell == pytest.approx(5.5, abs=1e-13)
    coefficients = load_igrf14_coefficients(epoch=1985.0)
    pilots = (nextafter(5.5, 5.0), 5.5, nextafter(5.5, 6.0))
    with monkeypatch.context() as patch:
        values = iter(pilots)
        patch.setattr(
            field, "shifted_dipole_l_shell_b_over_b0",
            lambda _: replace(dipole, l_shell=next(values)),
        )
        samples = field.ost_l_shell_b_over_b0_for_orbit((point,) * 3, coefficients)
    assert tuple(s.classifier_l_shell for s in samples) == pilots
    for sample in samples[:2]:
        assert sample.valid and sample.method == "igrf_rk4_minimum_b"
        assert sample.l_shell < 5.5
    outer = samples[2]
    assert outer.valid and outer.method == "ost_shifted_dipole_d21_d24"
    assert outer.alternative_l_shell == pytest.approx(samples[1].l_shell)
    assert any("different regions" in r for r in outer.incomplete_reasons)

    config = build_stage4_reference_config(SCENARIOS["LEO"], mode)
    for points, proton_support in (
        (samples[:2], "unavailable"),
        (samples[2:], "covered"),
        (samples, "partial_contribution"),
    ):
        monkeypatch.setattr(OstErbModel, "_field_line_samples", lambda *_: points)
        result = calculate_erb_pipeline(config=config, erb_model=OstErbModel())
        assert {p.spectrum.particle for p in result.shielded_products} == {
            Particle.PROTON, Particle.ELECTRON,
        }
        for product in result.shielded_products:
            spectrum = product.spectrum
            expected = proton_support if spectrum.particle is Particle.PROTON else "covered"
            params = dict(spectrum.transformation_chain[0].parameters)
            assert params["appendix_e_support"] == expected
            assert spectrum.completeness is SpectrumCompleteness.INCOMPLETE
            reasons = spectrum.incomplete_reasons
            assert any("no enclosing E.3 stencil" in r for r in reasons) == (expected != "covered")
            assert any("different regions" in r for r in reasons) == (outer in points)
        with pytest.raises(ValueError):
            result.production_release_products()
