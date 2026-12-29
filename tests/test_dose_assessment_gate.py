"""The ordinary project total requires all mission inputs; low-level subset APIs do not."""
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest

import radar.proton_si_support_output as support
from radar.calculation import _set_dose_pipeline_state
from radar.core.display_units import seconds_for_mission_years
from radar.core.products import SpectrumProduct
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig, ShieldingConfig
from radar.core.result import CalculationResult, ComponentStatus
from radar.core.spectra import (
    ModelReference, ParticleSpecies, ShieldingDescriptor, Spectrum1D, TransformationStep,
)
from radar.core.types import (
    AngularBasis, AssessmentMode, Particle, RadiationProductKind, RadiationSource,
    SpectrumAxisKind, SpectrumCompleteness, SpectrumLocation, SpectrumOrdinateBasis,
    SpectrumQuantity, TemporalBasis,
)
from radar.core.units import Unit
from radar.pipelines.erb import ErbPipelineResult
from radar.pipelines.gcr import GcrPipelineResult
from radar.pipelines.sep import SepPipelineResult

_T = 1.0
_DURATION = seconds_for_mission_years(1)


def _product(source: RadiationSource, *, electron: bool = False) -> SpectrumProduct:
    model = "on_orbit" if electron else f"{source.value}_proton_al_shielding_primary_survival_secondary"
    return SpectrumProduct(RadiationProductKind.MISSION_FLUENCE, Spectrum1D(
        x=(0.2, 1., 10.) if electron else (1.5, 2.5), y=(100., 10., 1.) if electron else (1., 2.),
        model=model, source=source, particle=Particle.ELECTRON if electron else Particle.PROTON,
        x_unit=Unit.MEV, y_unit=Unit.DIFFERENTIAL_FLUENCE, quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        angular_basis=AngularBasis.OMNIDIRECTIONAL_4PI, assessment_mode=AssessmentMode.CUMULATIVE,
        temporal_basis=TemporalBasis.MISSION_TOTAL, mission_duration_s=_DURATION,
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY, completeness=SpectrumCompleteness.COMPLETE,
        location=SpectrumLocation.ON_ORBIT if electron else SpectrumLocation.BEHIND_SHIELD,
        shielding=None if electron else ShieldingDescriptor("Al", _T),
        species=ParticleSpecies("e") if electron else ParticleSpecies("p", 1, 1),
        ordinate_basis=SpectrumOrdinateBasis.POINT_SAMPLE if electron else SpectrumOrdinateBasis.BIN_AVERAGE,
        bin_edges=None if electron else (1., 2., 3.),
        model_reference=ModelReference(model, "1", ("test",), ("synthetic",)),
        transformation_chain=(TransformationStep("test", "1"),),
    ))


def _run(
    protons: list[tuple[float, SpectrumProduct]], electrons: tuple[SpectrumProduct, ...],
    *, thicknesses: tuple[float, ...] = (_T,),
) -> CalculationResult:
    # Only the grouping layer uses stand-ins. The assessment, stopping integration,
    # SHIELDOSE-2, total formation and output are the real execution path.
    config = CalculationConfig(
        mission=MissionConfig(launch_year=2026, lifetime_years=1),
        orbit=OrbitConfig.circular(altitude_km=400., inclination_deg=51.6),
        shielding=ShieldingConfig(thicknesses),
    )
    def groups(source: RadiationSource) -> SimpleNamespace:
        return SimpleNamespace(shielding_let_by_thickness=tuple(
            SimpleNamespace(thickness_g_cm2=t, shielded_products=(p,), diagnostic_let_products=())
            for t, p in protons if p.spectrum.source is source
        ))
    erb = SimpleNamespace(on_orbit_products=electrons, shielding_by_thickness=tuple(
        SimpleNamespace(thickness_g_cm2=t, shielded_product=p)
        for t, p in protons if p.spectrum.source is RadiationSource.ERB
    ))
    return _set_dose_pipeline_state(
        result=CalculationResult(config), config=config,
        sep_pipeline_result=cast(SepPipelineResult, groups(RadiationSource.SEP)),
        gcr_pipeline_result=cast(GcrPipelineResult, groups(RadiationSource.GCR)),
        erb_pipeline_result=cast(ErbPipelineResult, erb),
    )


def _inputs() -> tuple[list[tuple[float, SpectrumProduct]], tuple[SpectrumProduct, ...]]:
    return [(_T, _product(s)) for s in (RadiationSource.SEP, RadiationSource.GCR, RadiationSource.ERB)], (
        _product(RadiationSource.ERB, electron=True),
    )


def _refused(result: CalculationResult, text: str) -> None:
    assert result.component_status("dose_pipeline") is ComponentStatus.INCOMPLETE
    ids = {t.table_id for t in result.output_tables}
    assert support.SUPPORT_TABLE_ID in ids
    assert not ids.intersection({"dose_by_thickness", "source_contributions", "dose_components"})
    assert text in dict(result.log.entries[-1].details)["reasons"]


def test_complete_total_accepts_represented_zero_proton_even_without_optional_pstar(monkeypatch):
    def missing():
        raise AssertionError("A routine calculation must not open the PSTAR reference")
    monkeypatch.setattr(support, "load_pstar_silicon", missing)
    protons, e = _inputs()
    _, first = protons[0]
    protons[0] = (_T, replace(first, spectrum=replace(first.spectrum, y=(0., 0.))))
    r = _run(protons, e)
    assert r.component_status("dose_pipeline") is ComponentStatus.COMPLETED
    tables = {t.table_id: t for t in r.output_tables}
    assert tables["dose_by_thickness"].rows[0].cells[1] > 0
    assert len(tables["dose_components"].rows) == 4  # 3 p + incident electron/brems
    assert {row.cells[3] for row in tables[support.SUPPORT_TABLE_ID].rows} == {
        "covered", "zero_represented_fluence",
    }
    assert {row.cells[2] for row in tables[support.SUPPORT_TABLE_ID].rows} == {"catima"}


@pytest.mark.parametrize(("case", "reason"), [
    ("missing", "missing shielded proton"), ("duplicate", "ambiguous products"),
    ("invalid_extra", "wrong mode, location or shield"), ("extra_thickness", "unexpected backend"),
    ("incomplete", "not qualified"), ("wrong_mission", "requested SAS"),
    ("edge", "proton Si electronic LET dose domain is incomplete"),
])
def test_invalid_proton_input_never_produces_a_partial_total(case: str, reason: str) -> None:
    protons, electrons = _inputs()
    _, p = protons[0]
    if case == "missing":
        protons.pop()
    elif case == "duplicate":
        protons.append((_T, p))
    elif case in ("invalid_extra", "extra_thickness"):
        wrong = replace(p, spectrum=replace(p.spectrum, shielding=ShieldingDescriptor("Al", 2.)))
        protons.append((_T if case == "invalid_extra" else 2., wrong))
    elif case == "incomplete":
        protons[0] = (_T, replace(p, spectrum=replace(p.spectrum,
            completeness=SpectrumCompleteness.INCOMPLETE, incomplete_reasons=("not qualified",))))
    elif case == "wrong_mission":
        protons[0] = (_T, replace(p, spectrum=replace(p.spectrum, mission_duration_s=2*_DURATION)))
    else:
        from math import nextafter

        edge = nextafter(support.load_normative_proton_si_let_table().energy_mev[0], 0.)
        protons[0] = (_T, replace(p, spectrum=replace(p.spectrum, bin_edges=(edge, 2., 3.))))
    _refused(_run(protons, electrons), reason)


@pytest.mark.parametrize(("case", "reason"), [
    ("missing", "found 0"), ("duplicate", "found 2"), ("not_orbit", "ON_ORBIT"),
    ("incomplete", "unknown electron component"), ("zero", ">=2 positive samples"),
    ("histogram", "expected point samples"),
])
def test_incident_electron_is_independently_mandatory(case: str, reason: str) -> None:
    protons, electrons = _inputs()
    e, = electrons
    if case == "missing":
        electrons = ()
    elif case == "duplicate":
        electrons += (e,)
    elif case == "not_orbit":
        electrons = (replace(e, spectrum=replace(e.spectrum, location=SpectrumLocation.BEHIND_SHIELD,
                     shielding=ShieldingDescriptor("Al", _T))),)
    elif case == "incomplete":
        electrons = (replace(e, spectrum=replace(e.spectrum, completeness=SpectrumCompleteness.INCOMPLETE,
                     incomplete_reasons=("unknown electron component",))),)
    elif case == "zero":
        electrons = (replace(e, spectrum=replace(e.spectrum, y=(0., 0., 0.))),)
    else:
        electrons = (replace(e, spectrum=replace(e.spectrum, bin_edges=(0.1, 0.5, 2., 11.),
                     ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE)),)
    _refused(_run(protons, electrons), reason)


def test_missing_working_table_does_not_promote_pstar(monkeypatch):
    def missing():
        raise FileNotFoundError("missing working resource")
    monkeypatch.setattr(support, "load_normative_proton_si_let_table", missing)
    _refused(_run(*_inputs()), "missing working resource")


def test_missing_one_source_only_at_second_shield_refuses_the_total() -> None:
    protons, electrons = _inputs()
    extra = [(2., replace(p, spectrum=replace(p.spectrum, shielding=ShieldingDescriptor("Al", 2.))))
             for _, p in protons if p.spectrum.source is not RadiationSource.GCR]
    r = _run(protons + extra, electrons, thicknesses=(_T, 2.))
    _refused(r, "source=gcr, shielding=2 g/cm2: missing shielded proton")
    report, = r.output_tables
    assert len(report.rows) == 6
