"""Offline IRENE profile: no CLI, proprietary data or network needed for the unit tests."""

from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pytest

from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE, MethodologyProfile, SourceModelFamily
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.project_snapshot import (
    calculation_config_from_snapshot,
    calculation_config_snapshot,
)
from radar.core.types import AssessmentMode, DoseQuantity, Particle, SpectrumCompleteness
from radar.core.units import Unit
from radar.data.audit import normative_resource_paths_for_profile
from radar.erb import ErbModelInput, IreneErbModel, IreneError, OstErbModel, irene, irene_cli
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene_io import IreneSamples
from radar.erb.output_tables import erb_product_output_tables
from radar.model_registry import source_model_instances_for_config
from radar.pipelines.erb import calculate_erb_pipeline
from radar.shielding.electron_al import (
    ElectronAlRangeEnergyTable,
    shield_electron_spectrum_primary_through_al,
)


def config(years: int = 5) -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(2026, years),
        orbit=OrbitConfig.circular(400.0, 51.6),
        methodology=MethodologyConfig(profile=DEFAULT_ENGINEERING_PROFILE),
    )


def test_engineering_is_local_explicit_and_never_substituted(monkeypatch, tmp_path):
    cfg = config()
    assert calculation_config_from_snapshot(calculation_config_snapshot(cfg)) == cfg
    model = source_model_instances_for_config(cfg)[2]
    assert isinstance(model, IreneErbModel)
    assert model.metadata.model_family is SourceModelFamily.IRENE_AE9_AP9
    ost = replace(cfg, methodology=MethodologyConfig())
    assert ost.methodology.profile is MethodologyProfile.OST_134_1044_2007
    assert isinstance(source_model_instances_for_config(ost)[2], OstErbModel)
    assert not any(
        p.startswith("erb/")
        for p in normative_resource_paths_for_profile(DEFAULT_ENGINEERING_PROFILE)
    )
    with pytest.raises(ValueError, match="does not match"):
        calculate_erb_pipeline(ost, model)
    monkeypatch.delenv(irene_cli.IRENE_HOME_VARIABLE, raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected process"))
    with pytest.raises(IreneError, match="RADAR_IRENE_HOME"):
        replace(model, steps_per_orbit=2).calculate(ErbModelInput(cfg))
    monkeypatch.setenv(irene_cli.IRENE_HOME_VARIABLE, str(tmp_path))
    with pytest.raises(IreneError, match="Missing"):
        irene_cli.verify_installation()
    bad = tmp_path / "win64" / "bin" / "CmdLineIrene.exe"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not the verified distribution")
    with pytest.raises(IreneError, match="SHA-256"):
        irene_cli.verify_installation()
    for path in (Path("relative"), Path("//remote/share/irene")):
        with pytest.raises(IreneError, match="absolute local"):
            irene_cli.verify_installation(path)


def test_cli_saves_profile_without_executable_and_fails_before_output(
    tmp_path, monkeypatch, capsys
):
    from radar.__main__ import main
    from radar.project_io import load_project_config

    original = tmp_path / "input.radar.json"
    output = tmp_path / "out.radar.json"
    monkeypatch.delenv(irene_cli.IRENE_HOME_VARIABLE, raising=False)
    assert (
        main(
            [
                "init",
                str(original),
                "--launch-year",
                "2026",
                "--lifetime-years",
                "5",
                "--profile",
                "engineering",
            ]
        )
        == 0
    )
    assert load_project_config(original).methodology.profile is DEFAULT_ENGINEERING_PROFILE
    prior = original.read_bytes()
    assert main(["run", str(original), "--output", str(output)]) == 1
    assert "RADAR_IRENE_HOME" in capsys.readouterr().err
    assert not output.exists()
    assert original.read_bytes() == prior


def _simulate(positions, proton, electron, *, home):
    assert home is None
    assert positions.shape == (20, 4)
    assert 61041.0 < positions[0, 0] < 61042.0
    assert np.all(np.diff(positions[:, 0]) > 0)
    assert (proton[0], proton[-1]) == (0.1, 2000.0)
    assert (electron[0], electron[-1]) == (0.04, 10.0)

    def samples(grid, value):
        flux = np.full((len(positions), len(grid)), value)
        flux[0] *= 3.0
        flux[-1] = 0.0
        lm = np.full(len(positions), 2.0)
        lm[-1] = -1.0e31
        return IreneSamples(flux, lm, lm == -1.0e31, "a" * 64, "b" * 64)

    return samples(proton, 2.0), samples(electron, 5.0)


def test_energy_grids_retain_database_knots_and_comparison_thresholds():
    for grid, knots, count, comparison in (
        (irene.AP9_MEV, irene.AP9_KNOTS_MEV, 25, (0.2, 0.6, 1.25, 3, 5, 12.5, 30, 50, 125, 300)),
        (
            irene.AE9_MEV,
            irene.AE9_KNOTS_MEV,
            21,
            (0.16, 0.35, 0.6, 0.9, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5),
        ),
    ):
        assert len(set(knots)) == count
        assert set(knots).union(comparison) <= set(grid)
        assert tuple(sorted(set(grid))) == grid
        assert all(float(f"{energy:.6g}") == energy for energy in grid)
    assert {6.0, 8.0, 10.0} <= set(irene.AP9_MEV)


def test_ae9_linear_source_remap_preserves_legacy_electron_default(monkeypatch):
    monkeypatch.setattr(irene, "run_irene", _simulate)
    result = IreneErbModel(steps_per_orbit=2).calculate(ErbModelInput(config()))
    source = replace(result.spectra[3], x=(1.0, 4.0), y=(1.0, 16.0))
    step = source.transformation_chain[-1]
    legacy = replace(
        source,
        transformation_chain=(replace(step, parameters=()),),
    )
    table = ElectronAlRangeEnergyTable((0.5, 10.0), (0.5, 10.0), (1.0, 1.0))

    def through_al(s):
        return shield_electron_spectrum_primary_through_al(
            spectrum=s, table=table, thickness_g_cm2=0.5
        )

    # R(E)=E maps [0.5, 2] to [1, 2.5]. Average 5E-4 versus E².
    mapped = through_al(source)
    assert mapped.y[0] == pytest.approx(4.75)
    assert (
        dict(mapped.transformation_chain[-1].parameters)["input_reconstruction"]
        == "piecewise_linear"
    )
    assert through_al(legacy).y[0] == pytest.approx(3.25)


@pytest.mark.parametrize("years", [1, 5])
def test_time_basis_and_full_window_denominator(monkeypatch, years):
    monkeypatch.setattr(irene, "run_irene", _simulate)
    result = IreneErbModel(steps_per_orbit=2).calculate(ErbModelInput(config(years)))
    assert len(result.products) == 6
    for start, base in ((0, 2.0), (3, 5.0)):
        mean, peak, cumulative = result.spectra[start : start + 3]
        assert peak.y_unit is mean.y_unit is Unit.DIFFERENTIAL_FLUX
        assert cumulative.y_unit is Unit.DIFFERENTIAL_FLUENCE
        assert peak.mission_duration_s is None
        np.testing.assert_allclose(mean.y, base * 21 / 20)
        np.testing.assert_allclose(peak.y, base * 3)
        np.testing.assert_allclose(cumulative.y, base * 21 / 20 * ERB_SECONDS_PER_YEAR * years)
        assert all(
            s.completeness is SpectrumCompleteness.INCOMPLETE for s in (mean, peak, cumulative)
        )
        for s in (mean, peak, cumulative):
            assert any("19/20" in msg for msg in s.incomplete_reasons)
    tables = erb_product_output_tables(result.products)
    assert all("IRENE" in t.title and "19" in t.title for t in tables)
    assert "не экстремум" in tables[1].title


@pytest.mark.parametrize("lm", [-1.0e31, -1.7, 0.0])
def test_single_angle_diagnostic_does_not_veto_native_mean_or_peak(monkeypatch, lm):
    def run(*args, **kwargs):
        samples = _simulate(*args, **kwargs)
        for data in samples:
            data.lm90[:] = lm
            data.missing_pair90[:] = True
        return samples

    monkeypatch.setattr(irene, "run_irene", run)
    result = IreneErbModel(steps_per_orbit=2).calculate(ErbModelInput(config(1)))
    mean, peak, cumulative = result.spectra[:3]
    np.testing.assert_allclose(mean.y, 2.1)
    np.testing.assert_allclose(peak.y, 6.0)
    np.testing.assert_allclose(cumulative.y, 2.1 * ERB_SECONDS_PER_YEAR)
    metadata = dict(peak.transformation_chain[0].parameters)
    assert metadata["irene_flux_samples"] == "20"
    assert metadata["irene_lm_positive_90"] == "0"
    assert metadata["irene_lm_fill_90"] == ("20" if lm == -1.0e31 else "0")
    assert metadata["irene_lm_other_90"] == ("0" if lm == -1.0e31 else "20")
    assert metadata["irene_nonzero_missing_pair_90"] == "19"
    assert metadata["irene_zero_vectors"] == "1"
    assert all(s.completeness is SpectrumCompleteness.INCOMPLETE for s in result.spectra)


@pytest.mark.parametrize("mode", list(AssessmentMode))
def test_pipeline_respects_requested_mode(monkeypatch, mode):
    monkeypatch.setattr(irene, "run_irene", _simulate)
    monkeypatch.setattr(irene, "AP9_MEV", (0.1, 3.0, 50.0, 300.0, 2000.0))
    monkeypatch.setattr(irene, "AE9_MEV", (0.04, 0.5, 1.5, 6.5, 10.0))
    cfg = config()
    cfg = replace(cfg, shielding=replace(cfg.shielding, thicknesses_g_cm2=(0.1,)))
    if mode is AssessmentMode.PEAK:
        cfg = replace(
            cfg,
            assessment_mode=mode,
            dose_quantity=DoseQuantity.DOSE_RATE,
            dose_unit=Unit.RAD_PER_SECOND,
        )
    model = replace(source_model_instances_for_config(cfg)[2], steps_per_orbit=2)
    result = calculate_erb_pipeline(cfg, model)
    expected = {
        (depth, particle)
        for depth in cfg.shielding.thicknesses_g_cm2
        for particle in (Particle.PROTON, Particle.ELECTRON)
    }
    assert len(result.shielding_by_thickness) == len(expected)
    assert {
        (item.thickness_g_cm2, item.source_product.spectrum.particle)
        for item in result.shielding_by_thickness
    } == expected
    assert result.assessment_products
    for p in result.assessment_products:
        assert p.spectrum.assessment_mode is mode
        assert p.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
        assert dict(p.spectrum.transformation_chain[0].parameters)["irene_version"] == "1.58.001"
    assert result.shielded_products
    for table in result.calculation_result.output_tables:
        assert dict(table.metadata)["irene_flux_samples"] == "20"
        assert dict(table.metadata)["irene_lm_positive_90"] == "19"
        assert "irene_valid_samples" not in dict(table.metadata)
    with pytest.raises(ValueError, match="incomplete"):
        result.production_release_products()


@pytest.mark.parametrize(
    "log,code",
    [
        (b"Progress = 100", 0),
        (b"Progress = 100 Completed processing", 1),
        (b"Warning: missing input. Progress = 100 Completed processing", 0),
    ],
)
def test_failed_job_rejects_apparent_success(tmp_path, monkeypatch, log, code):
    def run(argv, **kwargs):
        assert argv[1:] == ["-i", "AP9.txt"]
        assert kwargs["cwd"] == tmp_path
        assert not kwargs.get("shell")
        config_text = (tmp_path / "AP9.txt").read_text(encoding="ascii")
        assert "FluxType: 1PtDiff" in config_text and "FluxOut: Mean" in config_text
        return subprocess.CompletedProcess(argv, code, stdout=log)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(IreneError, match="finish cleanly"):
        irene_cli._run_one(tmp_path, tmp_path, np.ones((1, 4)), "AP9", (1.0, 2.0))
