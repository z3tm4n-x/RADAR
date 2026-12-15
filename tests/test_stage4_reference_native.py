"""Portable Stage-4 native-provider evidence; synthetic stopping, no gold values."""
from __future__ import annotations

from dataclasses import replace
from importlib import import_module
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from radar.core.products import SpectrumProduct
from radar.core.profiles import ERB_PROJECT_PROFILES, MethodologyProfile
from radar.core.spectra import ParticleSpecies, ShieldingDescriptor
from radar.core.types import AssessmentMode, RadiationSource, SpectrumOrdinateBasis
from radar.data.audit import DataAuditReport, DataAuditScope
from radar.shielding.hze_policy import (
    CatimaHzeTransportOptions, HzeTransportOptions, SrimHzeTransportOptions,
)
from radar.shielding.let_combined import combine_hze_let_spectra
from radar.validation import stage4_spectra as runner
from test_catima_hze_pipeline import options as catima_options
from test_srim_hze_pipeline import _product
from test_srim_runtime_policy_output import _options as srim_options

# Reuse the old portable fixtures without widening this check to unrelated
# historical tests' untyped JSON assertions.
_legacy_fixtures = import_module("test_stage4_spectrum_validation_runner")


def _clean_ost_audit() -> DataAuditReport:
    return cast(DataAuditReport, _legacy_fixtures._clean_ost_audit())


def _fake_execution() -> runner.Stage4CaseExecution:
    return cast(runner.Stage4CaseExecution, _legacy_fixtures._fake_execution())


def _fake_source_execution(source: RadiationSource) -> runner.Stage4SourceExecution:
    return cast(runner.Stage4SourceExecution, _legacy_fixtures._fake_source_execution(source))


def _native_source(
    selected: HzeTransportOptions, source: RadiationSource, mode: AssessmentMode,
    *, missing: bool = False,
) -> runner.Stage4SourceExecution:
    original = _product(source=source, peak=mode is AssessmentMode.PEAK)
    products: tuple[SpectrumProduct, ...] = (original,)
    if missing:
        products += tuple(_product(
            source=source, peak=mode is AssessmentMode.PEAK, y=(0., 0., 0.),
            species=ParticleSpecies(f"Missing{z}", z, 2*z),
        ) for z in (*range(84, 90), 91))
    stages = []
    for shield in runner.STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2:
        native = selected.calculate(products=products, thicknesses_g_cm2=(shield,), assessment_mode=mode)
        species_let = tuple(c.let_product.spectrum for c in native.cases if c.let_product is not None)
        first = next(c.let_product for c in native.cases if c.let_product is not None)
        assert first is not None
        aggregate = SpectrumProduct(first.kind, combine_hze_let_spectra(hze_let_spectra=species_let))
        stages.append(runner.Stage4ShieldExecution(
            shield, (*tuple(c.energy_product for c in native.cases if c.energy_product is not None), aggregate),
            native.incomplete_reasons, native,
        ))
    zero = selected.calculate(products=products, thicknesses_g_cm2=(0.,), assessment_mode=mode)
    return runner.Stage4SourceExecution(
        source, "synthetic", "1", "synthetic", products, tuple(stages),
        runner.Stage4ZeroShieldExecution(
            tuple(c.energy_product for c in zero.cases if c.energy_product is not None),
            zero.incomplete_reasons, zero,
        ),
        ("Synthetic partial source roster, never a release",),
    )


@pytest.mark.parametrize("provider", ["srim", "catima"])
@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("mode", tuple(AssessmentMode))
def test_native_spectra_ledgers_and_zero_physics_are_distinct_from_release(
    provider: str, source: RadiationSource, mode: AssessmentMode,
) -> None:
    selected = srim_options() if provider == "srim" else catima_options()
    result = _native_source(selected, source, mode)
    config = runner.build_stage4_reference_config(runner.STAGE4_REFERENCE_SCENARIOS[1], mode)
    summary: Any = runner._source_summary(result, config)
    assert not summary["complete"]
    strict = summary["zero_shield_identity"]
    numeric = summary["native_zero_numeric_identity"]
    assert isinstance(strict, dict) and isinstance(numeric, dict)
    assert not strict["identity_passed"] and not strict["release_ready"]
    assert numeric["identity_passed"] and not numeric["normative_export_allowed"]
    assert numeric["products"][0]["metadata_changes"]
    assert numeric["strict_metadata_identity_gate_unchanged"]
    for stage in summary["behind_aluminium_shield"]:
        native = stage["native_hze_transport"]
        assert native["backend"] == selected.backend_id
        assert not native["normative_export_allowed"]
        assert not native["individual_hze_let_is_additional_assessment_contribution"]
        assert len(native["individual_hze_let"]) == 1
        assert len(stage["spectra"]) == 2  # one energy plus one aggregate, not a second species LET
        assert not any("aluminium depth does not match" in reason for reason in stage["incomplete_reasons"])
        case, = native["cases"]
        assert case["primary_ledger"]["source_integral"] == 140.
        assert case["let_ledger"] is not None and case["dataset_ref"]
        for spectrum in (*stage["spectra"], *native["individual_hze_let"]):
            assert len(spectrum["x"]) == len(spectrum["y"]) == spectrum["point_count"]
            assert spectrum["model"]
            assert spectrum["assessment_mode"] == mode.value
        assert native["time_factor"] == "none"


def test_missing_seven_zero_gcr_ions_keep_null_ledgers_and_explicit_energy_identity() -> None:
    result = _native_source(catima_options(), RadiationSource.GCR, AssessmentMode.CUMULATIVE, missing=True)
    config = runner.build_stage4_reference_config(
        runner.STAGE4_REFERENCE_SCENARIOS[1], AssessmentMode.CUMULATIVE,
    )
    summary: Any = runner._source_summary(result, config)
    assert summary["native_zero_numeric_identity"]["identity_passed"]
    assert len(summary["native_zero_numeric_identity"]["products"]) == 8
    native = summary["behind_aluminium_shield"][0]["native_hze_transport"]
    absent = [case for case in native["cases"] if not case["energy_product_available"]]
    assert [case["z"] for case in absent] == [84, 85, 86, 87, 88, 89, 91]
    assert all(case["primary_ledger"] is None and case["let_ledger"] is None
               and case["incomplete_reasons"] for case in absent)
    assert not summary["complete"]


@pytest.mark.parametrize("change", ["x", "y", "time", "bins", "material", "depth", "drop", "duplicate"])
def test_native_zero_numeric_check_rejects_real_changes(change: str) -> None:
    result = _native_source(catima_options(), RadiationSource.SEP, AssessmentMode.CUMULATIVE)
    zero = result.zero_shield
    product = zero.products[0]
    spectrum = product.spectrum
    changes: dict[str, Any] = {
        "x": {"x": (11., 31., 81.)}, "y": {"y": (1., 2., 2.)},
        "time": {"mission_duration_s": 1.},
        "bins": {"ordinate_basis": SpectrumOrdinateBasis.BIN_AVERAGE,
                 "bin_edges": (1., 20., 60., 100.)},
        "material": {"shielding": ShieldingDescriptor("Si", 0.)},
        "depth": {"shielding": ShieldingDescriptor("Al", 1.)},
    }
    products: tuple[SpectrumProduct, ...]
    if change == "drop":
        products = ()
    elif change == "duplicate":
        products = (product, product)
    else:
        products = (replace(product, spectrum=replace(spectrum, **changes[change])),)
    changed = replace(result, zero_shield=replace(zero, products=products))
    numeric = runner._native_zero_numeric_identity_summary(changed, AssessmentMode.CUMULATIVE)
    assert numeric is not None and not numeric["identity_passed"]


@pytest.mark.parametrize("change", ["source", "mode", "shield", "duplicate"])
def test_native_ledger_case_context_cannot_be_forged(change: str) -> None:
    result = catima_options().calculate(products=(_product(),), thicknesses_g_cm2=(1.,),
                                         assessment_mode=AssessmentMode.CUMULATIVE)
    source, mode, shield = RadiationSource.SEP, AssessmentMode.CUMULATIVE, 1.
    if change == "source":
        source = RadiationSource.GCR
    elif change == "mode":
        mode = AssessmentMode.PEAK
    elif change == "shield":
        shield = 3.
    else:
        result = replace(result, cases=(*result.cases, *result.cases))
    with pytest.raises(ValueError):
        runner._native_transport_summary(result, source=source, mode=mode, thickness=shield)


def test_native_runner_keeps_canonical_kp_three_and_freezes_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    selected = catima_options()
    seen = []
    messages: list[str] = []

    def execute(config: Any, **kwargs: Any) -> runner.Stage4CaseExecution:
        assert kwargs == {"hze_transport": selected} and config.kp == 3
        assert config.mission.lifetime_years == 5
        assert config.shielding.thicknesses_g_cm2 == runner.STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2
        seen.append(config)
        return runner.Stage4CaseExecution((
            _native_source(selected, RadiationSource.SEP, config.assessment_mode),
            _native_source(selected, RadiationSource.GCR, config.assessment_mode),
            _fake_source_execution(RadiationSource.ERB),
        ))

    monkeypatch.setattr(runner, "execute_stage4_reference_case", execute)
    monkeypatch.setattr(runner, "_runtime_input_hashes", lambda profile: {"synthetic.py": "a"*64})
    report: Any = runner.run_stage4_reference_validation(
        scenarios=runner.STAGE4_REFERENCE_SCENARIOS[:2], modes=(AssessmentMode.CUMULATIVE,),
        audit_provider=_clean_ost_audit, hze_transport=selected, progress=messages.append,
    )
    assert len(seen) == 2
    assert messages == ["Starting leo_cumulative", "Completed leo_cumulative",
                        "Starting geo_cumulative", "Completed geo_cumulative"]
    assert report["implementation_and_input_sha256"] == {"synthetic.py": "a"*64}
    assert report["hze_transport"]["dataset_sha256"] == selected.dataset.sha256
    assert all(case["native_zero_numeric_identities_pass"] for case in report["cases"])
    assert not report["release_gate"]["report_eligible_for_normative_export"]


@pytest.mark.parametrize("name,profile", ERB_PROJECT_PROFILES.items())
def test_current_erb_matrix_uses_selected_config_audit_and_inputs(
    name: str, profile: MethodologyProfile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = catima_options()
    audit = replace(_clean_ost_audit(), scope=DataAuditScope.for_profile(profile))
    audit_fn = Mock(return_value=audit)
    monkeypatch.setattr(runner, "audit_normative_resources", audit_fn)
    execute = Mock(return_value=_fake_execution())
    monkeypatch.setattr(runner, "execute_stage4_reference_case", execute)
    report: Any = runner.run_stage4_reference_validation(
        scenarios=runner.STAGE4_REFERENCE_SCENARIOS[:1], modes=(AssessmentMode.CUMULATIVE,),
        profile=profile, hze_transport=selected,
    )
    audit_fn.assert_called_once_with(strict=True, scope=audit.scope, hze_transport=selected)
    assert execute.call_args.args[0].methodology.profile is profile
    assert report["normative_data_audit"]["profile"] == profile.value
    assert report["cases"][0]["inputs"]["methodology_profile"] == profile.value
    paths = report["implementation_and_input_sha256"]
    assert len([p for p in paths if p.endswith(".asc")]) == (4 if name == "AE8/AP8" else 0)
    assert not any(p.endswith(("hze_si_let.csv", "ost_appendix_a_tables.json")) for p in paths)
    assert not report["release_gate"]["report_eligible_for_normative_export"]


def test_legacy_source_grid_hashes_still_pin_ost_resources() -> None:
    assert runner._runtime_input_hashes() == runner._runtime_input_hashes(
        MethodologyProfile.OST_134_1044_2007,
    )


def test_mismatched_audit_and_non_target_profiles_cannot_be_reported() -> None:
    forbidden = Mock(side_effect=AssertionError("No calculation"))
    with pytest.raises(ValueError, match="audit does not match"):
        runner.run_stage4_reference_validation(
            profile=MethodologyProfile.OST_WITH_IRENE_ERB,
            case_executor=forbidden, audit_provider=_clean_ost_audit,
        )
    with pytest.raises(ValueError, match="Stage-4 requires"):
        runner.run_stage4_reference_validation(
            profile=MethodologyProfile.OST_WITH_AE8_AP8_ERB, case_executor=forbidden,
        )
    with pytest.raises(SystemExit):
        runner.main(["--erb-model", "AE8/AP8", "--erb-model", "AE9/AP9"])
    forbidden.assert_not_called()


def test_native_selection_refuses_custom_executor_or_changing_code(monkeypatch: pytest.MonkeyPatch) -> None:
    selected = catima_options()
    execute = Mock(return_value=_fake_execution())
    with pytest.raises(ValueError, match="real Stage-4 executor"):
        runner.run_stage4_reference_validation(case_executor=execute, hze_transport=selected)
    execute.assert_not_called()
    monkeypatch.setattr(runner, "execute_stage4_reference_case", execute)
    monkeypatch.setattr(runner, "_runtime_input_hashes", Mock(side_effect=[{"a": "1"}, {"a": "2"}]))
    with pytest.raises(ValueError, match="changed during execution"):
        runner.run_stage4_reference_validation(
            scenarios=runner.STAGE4_REFERENCE_SCENARIOS[:1], modes=(AssessmentMode.CUMULATIVE,),
            audit_provider=_clean_ost_audit, hze_transport=selected,
        )


@pytest.mark.parametrize("args", [
    ["--srim-hze-bundle", "x"], ["--srim-hze-sha256", "a"*64],
    ["--catima-hze-bundle", "x"], ["--catima-hze-sha256", "a"*64],
    ["--srim-hze-bundle", "x", "--srim-hze-sha256", "a"*64,
     "--catima-hze-bundle", "y", "--catima-hze-sha256", "b"*64],
])
def test_cli_rejects_ambiguous_or_incomplete_selection_before_work(
    args: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = Mock(side_effect=AssertionError("Must fail before work"))
    monkeypatch.setattr(runner, "run_stage4_reference_validation", forbidden)
    monkeypatch.setattr(SrimHzeTransportOptions, "from_bundle", forbidden)
    monkeypatch.setattr(CatimaHzeTransportOptions, "from_bundle", forbidden)
    with pytest.raises(ValueError):
        runner.main(args)
    forbidden.assert_not_called()


def test_cli_preserves_existing_reports_before_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "existing.json"
    path.write_text("keep", encoding="utf-8")
    forbidden = Mock(side_effect=AssertionError("No calculation"))
    monkeypatch.setattr(runner, "run_stage4_reference_validation", forbidden)
    with pytest.raises(FileExistsError):
        runner.main(["--output", str(path)])
    assert path.read_text(encoding="utf-8") == "keep"
    forbidden.assert_not_called()


@pytest.mark.parametrize("provider", ["srim", "catima"])
@pytest.mark.parametrize("suffix", [".json", ".json.gz"])
def test_cli_native_provider_and_progress_preserve_json(
    provider: str, suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    selected = srim_options() if provider == "srim" else catima_options()
    cls = SrimHzeTransportOptions if provider == "srim" else CatimaHzeTransportOptions
    loader = Mock(return_value=selected)
    monkeypatch.setattr(cls, "from_bundle", loader)

    def calculate(**kwargs: Any) -> dict[str, object]:
        assert kwargs["hze_transport"] is selected
        assert kwargs["scenarios"] == runner.STAGE4_REFERENCE_SCENARIOS[1:2]
        assert kwargs["modes"] == (AssessmentMode.PEAK,)
        kwargs["progress"]("Starting geo_peak")
        return {"release_gate": {"blockers": ["diagnostic"]}}

    monkeypatch.setattr(runner, "run_stage4_reference_validation", calculate)
    output = tmp_path / f"new{suffix}"
    assert runner.main([
        "--scenario", "GEO", "--mode", "peak", "--output", str(output),
        f"--{provider}-hze-bundle", "input.json", f"--{provider}-hze-sha256", "a"*64,
        "--fail-on-release-blockers",
    ]) == 1
    payload = output.read_bytes()
    if suffix.endswith(".gz"):
        payload = gzip.decompress(payload)
    assert json.loads(payload)["release_gate"]["blockers"]
    captured = capsys.readouterr()
    assert captured.out == "" and "Starting geo_peak" in captured.err
    loader.assert_called_once_with(Path("input.json"), expected_sha256="a"*64)


@pytest.mark.parametrize("explicit", [True, False])
def test_real_executor_passes_provider_without_legacy_hze_load(
    monkeypatch: pytest.MonkeyPatch, explicit: bool,
) -> None:
    selected = catima_options()
    load = Mock(return_value=selected)
    monkeypatch.setattr("radar.shielding.hze_policy.load_default_catima", load)
    config = runner.build_stage4_reference_config(
        runner.STAGE4_REFERENCE_SCENARIOS[1], AssessmentMode.CUMULATIVE,
    )
    metadata = SimpleNamespace(name="synthetic", version="1", document="synthetic")
    model = SimpleNamespace(metadata=metadata)
    monkeypatch.setattr(runner, "build_pipeline_source_models", lambda config: SimpleNamespace(
        sep_model=model, gcr_model=model, erb_model=model,
    ))
    observed = []

    def pipeline(**kwargs: Any) -> SimpleNamespace:
        observed.append(kwargs)
        return SimpleNamespace(on_orbit_products=(), production_release_products=lambda: ())

    for name in ("calculate_sep_pipeline", "calculate_gcr_pipeline", "calculate_erb_pipeline"):
        monkeypatch.setattr(runner, name, pipeline)
    loader = Mock(return_value=object())
    monkeypatch.setattr(runner, "load_normative_shielding_tables", loader)
    for name in ("_positive_sep_shields", "_positive_gcr_shields", "_positive_erb_shields"):
        monkeypatch.setattr(runner, name, lambda *args: ())
    zero = runner.Stage4ZeroShieldExecution(())
    sep_zero, gcr_zero = Mock(return_value=zero), Mock(return_value=zero)
    monkeypatch.setattr(runner, "_zero_sep_shield", sep_zero)
    monkeypatch.setattr(runner, "_zero_gcr_shield", gcr_zero)
    monkeypatch.setattr(runner, "_zero_erb_shield", lambda *args: zero)
    runner.execute_stage4_reference_case(config, hze_transport=selected if explicit else None)
    assert load.call_count == int(not explicit)
    assert observed[0]["hze_transport"] is observed[1]["hze_transport"] is selected
    assert "hze_transport" not in observed[2]
    loader.assert_called_once_with(include_hze=False)
    assert sep_zero.call_args.args[2] is gcr_zero.call_args.args[2] is selected
