"""Pin current source nodes separately from the historical Stage 4.5 grids."""

from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from unittest.mock import Mock

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as GCR
from radar.core.constants import PROTON_BAND_EDGES_MEV
from radar.core.profiles import MethodologyProfile
from radar.core.spectra import Spectrum1D, TransformationStep
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.erb.irene import AP9_MEV, IreneMissionErbModel
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel
from radar.erb.shielding import calculate_erb_proton_shielding_spectrum
from radar.gcr import kinematics
from radar.gcr.shielding import calculate_gcr_proton_shielding_spectrum
from radar.physics import ost_rigidity
from radar.sep.model import ost_sep_required_hze_ions
from radar.shielding.catima_dataset import CatimaHzeDataset
from radar.shielding.hze_policy import CatimaHzeTransportOptions
from radar.shielding.mission_gl4 import MissionGL4
from radar.shielding.mission_grids import mission_grids, mission_source_models, proton_windows
from radar.shielding.primary_balance import source_count
from radar.shielding.resources import (
    ShieldingNormativeTables,
    load_normative_shielding_tables,
    proton_hze_model_info,
)
from radar.shielding.sep_proton import calculate_sep_proton_shielding_spectrum
from radar.validation import stage4_spectra as ref


def _digest(obj: object) -> str:
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


@pytest.mark.parametrize("historical", [False, True], ids=("ost-938", "archive-938.2720813"))
@pytest.mark.parametrize(
    ("level", "current_digest", "archive_digest", "protons", "shape"),
    [
        (
            2,
            "4548e90741b1528861ec1dbe00543274669abfa1d050f9df664bc43fec0c4f0b",
            "fd2299a3755b87887fdfefe454c88bed6fe5568884cd6eb13274656f12e47f36",
            449,
            (161, 165, 329),
        ),
        (
            4,
            "2520c109a14d36b189f65de62dfef941af3a31ff51d6c0316d2cfb0691359e46",
            "6b75f37fd1b34291c7062de48b4d9d5d98ff2563a404e31c838175b0ca2e8f63",
            609,
            (321, 329, 657),
        ),
    ],
)
def test_all_117_source_grids_and_lag_trace_match_mass_specific_controls(
    level: int, current_digest: str, archive_digest: str, protons: int,
    shape: tuple[int, int, int], historical: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Isolate the cause of the grid change. Only the historical control uses
    # the old mass for both R and beta; the current case is never patched.
    if historical:
        for module in (ost_rigidity, kinematics):
            monkeypatch.setattr(module, "OST_PROTON_REST_ENERGY_MEV", 938.2720813)
    cfg = ref.build_stage4_reference_config(
        ref.STAGE4_REFERENCE_SCENARIOS[0],
        AssessmentMode.PEAK,
        profile=MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
    )
    sep, gcr, erb = mission_source_models(cfg, level=level)
    assert isinstance(erb, McIlwainAe8Ap8ErbModel)
    assert (erb.anomaly_samples, erb.node_samples) == (384, 288)
    assert erb.true_anomaly and erb.peak_rounds == 9
    assert gcr.lag_boundary_grid and gcr.solar_activity is not None
    assert (
        len(gcr.energy_grid_mev_per_nucleon),
        len(sep.energy_grid_mev),
        len(sep.hze_energy_grid_mev_per_nucleon),
    ) == shape
    plan = gcr._prepare_event_grid(gcr.solar_activity)
    assert plan is not None and len(plan.ions) == 92
    assert len(plan.ions[0].energy_grid_mev_per_nucleon) == protons

    # Archive only: s45_v3_guards.json.gz, SHA-256 944316b3…22cd07d8: LEO, peak,
    # on_orbit_sources keyed by source:Z, recording (x, GCR guard step or null).
    grids: dict[str, object] = {
        f"gcr:{z}": (p.energy_grid_mev_per_nucleon, asdict(p.transformation))
        for z, p in enumerate(plan.ions, start=1)
    }
    grids["sep:1"] = (sep.energy_grid_mev, None)
    for z, _ in ost_sep_required_hze_ions():
        grids[f"sep:{z}"] = (sep.hze_energy_grid_mev_per_nucleon, None)
    assert len(grids) == 117
    assert current_digest != archive_digest
    assert _digest(grids) == (archive_digest if historical else current_digest)


def test_source_levels_are_nested_and_do_not_change_exit_histograms() -> None:
    a, b = mission_grids(), mission_grids(4)
    assert a.gcr_base == b.gcr_base[::2]
    assert a.sep_proton == b.sep_proton[::2]
    assert a.sep_hze == b.sep_hze[::2]
    edges = proton_windows()
    assert {s: len(x) - 1 for s, x in edges.items()} == {
        "gcr": 81,
        "sep": 83,
        "ap8": 35,
        "ap9": 107,
    }
    # Exact domain arrays of the stage 4.5 control, not re-created from centre counts.
    assert _digest(edges) == "a577601e7d53661066785a2147e20544df93e854df12ee257f3ff0487bdcef65"


@pytest.mark.parametrize("value", [True, 1, 2.0, 3, 5])
def test_only_the_two_control_levels_are_admitted(value: int) -> None:
    with pytest.raises(ValueError, match="level 2 or 4"):
        mission_grids(value)


@pytest.fixture(scope="module")
def proton_tables() -> ShieldingNormativeTables:
    return load_normative_shielding_tables(include_hze=False)


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
@pytest.mark.parametrize("level", [2, 4])
def test_equatorial_proton_cutoff_is_not_spread_across_ten_gev(
    source: RadiationSource, level: int, proton_tables: ShieldingNormativeTables,
) -> None:
    """A synthetic turn-on separates interpolation, CSDA and output grouping."""
    grids = mission_grids(level, full_protons=True)
    galactic = source is RadiationSource.GCR
    grid = grids.gcr_proton if galactic else grids.sep_proton
    run = calculate_gcr_proton_shielding_spectrum if galactic else calculate_sep_proton_shielding_spectrum
    quantity = (SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if galactic
                else SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX)
    incident = Spectrum1D(
        x=grid, y=tuple(float(e > 10_400.) for e in grid), x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUX, quantity=quantity, particle=Particle.PROTON,
        source=source, model="test", location=SpectrumLocation.ON_ORBIT,
        assessment_mode=AssessmentMode.PEAK,
    )
    al = proton_tables.proton_al_range
    highest_entry = al.energy_at_range(al.range_at_energy(10_000.) + 10.)
    assert source_count(incident, 1., highest_entry) == 0.
    # No TENDL data here. Check energy loss and the output representation,
    # independently of the already tested secondary reaction operator.
    result = run(
        spectrum=incident, tables=proton_tables, thickness_g_cm2=10.,
        include_secondary_protons=False,
    )
    assert result.total.bin_edges is not None
    assert set(PROTON_BAND_EDGES_MEV) <= set(result.total.bin_edges)
    assert result.total.bin_edges[-1] == grid[-1] == 100_000.
    assert source_count(result.total, 5000., 10_000.) == 0.
    assert source_count(result.total, 10_000., 15_000.) > 0.
    assert result.total.integral_conserved() == pytest.approx(incident.integral_conserved(), rel=1e-12)


@pytest.mark.parametrize("enabled", [False, True])
def test_catima_metadata_preserves_the_selected_proton_operator(enabled: bool) -> None:
    catima = CatimaHzeTransportOptions(CatimaHzeDataset("a" * 64, {}, {}))
    provider = Mock(spec=MissionGL4, fingerprint="b" * 64)
    info = proton_hze_model_info(
        name="shielding",
        version="base",
        source="tables",
        hze_transport=catima,
        mission_gl4=provider if enabled else None,
    )
    backend = "gl4" if enabled else "legacy"
    assert info.version == f"{backend}_protons_native_catima_hze_v1"
    assert info.status == "diagnostic" and catima.dataset.sha256 in info.source
    assert (provider.fingerprint in info.source) is enabled


@pytest.mark.parametrize("key", ["sep", "gcr", "ap8", "ap9"])
@pytest.mark.parametrize(
    ("d", "enabled"), [(0.01, True), (0.0, True), (0.01, False)], ids=["gl4", "zero", "omitted"]
)
def test_unsplit_incident_grid_and_zero_shield_identity(
    key: str,
    d: float,
    enabled: bool,
    proton_tables: ShieldingNormativeTables,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolate routing and the primary operators from the GL4 coefficient tests."""
    windows = proton_windows()
    ap8 = windows["ap8"]
    source, grid = {
        "sep": (RadiationSource.SEP, mission_grids().sep_proton),
        "gcr": (RadiationSource.GCR, mission_grids().gcr_base),
        "ap8": (RadiationSource.ERB, tuple(sqrt(a * b) for a, b in zip(ap8, ap8[1:]))),
        "ap9": (RadiationSource.ERB, AP9_MEV),
    }[key]
    legacy = TransformationStep(
        "test", "1", (("irene_secondary_source", "linear_adaptive_midpoints"),)
    )
    spectrum = Spectrum1D(
        x=grid,
        y=(0.5,) * len(grid),
        x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUX,
        quantity=SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
        particle=Particle.PROTON,
        source=source,
        model="test",
        location=SpectrumLocation.ON_ORBIT,
        assessment_mode=AssessmentMode.PEAK,
        transformation_chain=(legacy,) if key == "ap9" else (),
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE
        if key == "ap8"
        else SpectrumOrdinateBasis.POINT_SAMPLE,
        bin_edges=ap8 if key == "ap8" else None,
    )
    provider = Mock(spec=MissionGL4)
    provider.secondary.side_effect = lambda incident, primary, d: replace(
        primary, y=(1.0,) * len(primary.x)
    )
    run = (
        partial(calculate_gcr_proton_shielding_spectrum, proton_output_energy_centers_mev=GCR)
        if source is RadiationSource.GCR
        else calculate_sep_proton_shielding_spectrum
        if source is RadiationSource.SEP
        else calculate_erb_proton_shielding_spectrum
    )
    if d:
        module = {
            RadiationSource.GCR: "radar.gcr.shielding",
            RadiationSource.SEP: "radar.shielding.sep_proton",
            RadiationSource.ERB: "radar.erb.shielding",
        }[source]
        monkeypatch.setattr(
            f"{module}.calculate_secondary_proton_spectrum_through_al",
            Mock(side_effect=AssertionError("Unexpected legacy secondary response")),
        )
    result = run(
        spectrum=spectrum,
        tables=replace(proton_tables, mission_gl4=provider),
        thickness_g_cm2=d,
        include_secondary_protons=enabled,
    )
    if d:
        expected = windows[key]
        if key in ("ap8", "ap9"):
            expected = proton_windows(full_protons=True)[key]
            assert expected[0] == 0.01
        if key == "ap9":
            table = proton_tables.proton_al_range
            cutoff = table.energy_at_range(table.range_at_energy(AP9_MEV[-1]) - d)
            expected = (*expected[:-1], cutoff, AP9_MEV[-1])
        assert result.primary.bin_edges == result.primary_survived.bin_edges == expected
        assert result.total.bin_edges == expected
    else:
        assert (result.total.x, result.total.y) == (spectrum.x, spectrum.y)
    if d and enabled:
        provider.secondary.assert_called_once_with(spectrum, result.primary_survived, d)
        assert result.total.y == tuple(v + 1.0 for v in result.primary_survived.y)
    else:
        provider.secondary.assert_not_called()


def test_equatorial_ap8_and_full_irene_are_explicit_alternatives() -> None:
    from radar.erb.irene_replay import IreneBlockReplay

    geo = next(s for s in ref.STAGE4_REFERENCE_SCENARIOS if s.name == "GEO")
    config = ref.build_stage4_reference_config(
        geo, AssessmentMode.CUMULATIVE, profile=MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN
    )
    _, _, ap8 = mission_source_models(config)
    assert isinstance(ap8, McIlwainAe8Ap8ErbModel)
    assert (ap8.anomaly_samples, ap8.node_samples) == (96, 72)
    preview = ref.build_stage4_reference_config(
        geo, AssessmentMode.CUMULATIVE, profile=MethodologyProfile.OST_WITH_IRENE_ERB
    )
    with pytest.raises(ValueError, match="irene-full-mission"):
        mission_source_models(preview)
    replay = IreneBlockReplay(Path("unused.json"), "0" * 64)
    with pytest.raises(ValueError, match="Block replay requires"):
        mission_source_models(config, replay=replay)
    full = replace(preview, irene_full_mission=True)
    _, _, ap9 = mission_source_models(full)
    assert isinstance(ap9, IreneMissionErbModel) and ap9.scale == 2 and ap9.replay is None
    _, _, cached = mission_source_models(full, replay=replay)
    assert isinstance(cached, IreneMissionErbModel) and cached.replay is replay
    with pytest.raises(ValueError, match="McIlwain or full-mission IRENE"):
        mission_source_models(ref.build_stage4_reference_config(geo, AssessmentMode.PEAK))
