"""Batch input tests use no local archives, native field traces or network."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import ModuleType

import pytest

from radar.core.spectra import ModelReference, ParticleSpecies, Spectrum1D
from radar.core.types import (
    AngularBasis, AssessmentMode, Particle, RadiationSource, SpectrumAxisKind,
    SpectrumLocation, SpectrumQuantity, TemporalBasis,
)
from radar.core.units import Unit
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS, build_stage4_reference_config


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import stage4_secondary_batch_inputs
        return stage4_secondary_batch_inputs


@pytest.mark.parametrize("source", ["sep", "gcr", "erb"])
@pytest.mark.parametrize("mode", ["peak", "cumulative"])
def test_time_and_source_scope(tool: ModuleType, source: str, mode: str) -> None:
    c = mode == "cumulative"
    s = Spectrum1D(x=(1., 2.), y=(0., 0.), particle=Particle.PROTON, source=RadiationSource(source),
                   model="test", model_reference=ModelReference("test", tool.VERSIONS[source]),
                   species=ParticleSpecies("p", 1, 1), assessment_mode=AssessmentMode(mode),
                   x_unit=Unit.MEV, y_unit=Unit.DIFFERENTIAL_FLUENCE if c else Unit.DIFFERENTIAL_FLUX,
                   location=SpectrumLocation.ON_ORBIT, axis_kind=SpectrumAxisKind.KINETIC_ENERGY,
                   angular_basis=AngularBasis.OMNIDIRECTIONAL_4PI,
                   quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE if c else
                   SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX if source == "sep" else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
                   temporal_basis=TemporalBasis.MISSION_TOTAL if c else
                   TemporalBasis.SEP_PEAK if source == "sep" else TemporalBasis.SOURCE_MAXIMUM,
                   mission_duration_s=157788000. if c else None)
    kind = tool.expected_kind(source, mode)
    tool.validate(s, source, mode, kind)  # genuine all-zero ordinate is not missing
    if source == "gcr":
        assert tool.VERSIONS[source] == "ost_134_1044_2007_change_2_appendix_v_v4"
        live = replace(s, model_reference=ModelReference("test", OST_GCR_SOURCE_VERSION))
        tool.validate(live, source, mode, kind, current_gcr=True)
        with pytest.raises(ValueError, match="Unexpected"):
            tool.validate(s, source, mode, kind, current_gcr=True)
        with pytest.raises(ValueError, match="Unexpected"):
            tool.validate(live, source, mode, kind)
    else:
        with pytest.raises(ValueError, match="requires a GCR source"):
            tool.validate(s, source, mode, kind, current_gcr=True)
    if source == "erb":
        current = replace(s, model_reference=ModelReference("test", "ost_appendix_a_v4"))
        tool.validate(current, source, mode, kind, rebuild_erb=True)
        with pytest.raises(ValueError, match="Unexpected"):
            tool.validate(current, source, mode, kind)
        with pytest.raises(ValueError, match="Unexpected"):
            tool.validate(s, source, mode, kind, rebuild_erb=True)
    with pytest.raises(ValueError, match="Unexpected"):
        tool.validate(s, source, mode, "mean_flux")
    with pytest.raises(ValueError, match="Unexpected"):
        tool.validate(replace(s, model_reference=ModelReference("test", "historical")), source, mode, kind)


def test_wrong_profile_orbit_or_inputs_fail_closed(tool: ModuleType, tmp_path: Path) -> None:
    s = STAGE4_REFERENCE_SCENARIOS[0]
    cfg = json.loads(json.dumps(asdict(build_stage4_reference_config(s, AssessmentMode.PEAK))))
    tool._same_reference(s.name, cfg)
    cfg["kp"] += 1
    with pytest.raises(ValueError, match="Different"):
        tool._same_reference(s.name, cfg)
    path = tmp_path / "fake"
    path.write_bytes(b"not another gzip")
    with pytest.raises(ValueError, match="SHA-256"):
        tool.levels(path, path)
    with pytest.raises(ValueError, match="level"):
        tool.sources(1)
