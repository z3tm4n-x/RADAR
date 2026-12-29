"""Offline McIlwain source: profile identity, numerical contracts and a real IRBEM replay."""

from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from radar.core.profiles import MethodologyProfile, SourceModelFamily
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.project_snapshot import calculation_config_from_snapshot, calculation_config_snapshot
from radar.core.types import AssessmentMode, DoseQuantity, SpectrumCompleteness
from radar.core.units import Unit
from radar.data.audit import normative_resource_paths_for_profile
from radar.erb import Ae8Ap8ErbModel, ErbModelInput, McIlwainAe8Ap8ErbModel, OstErbModel
from radar.erb import mcilwain as lm
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irbem import AE8_LIMITS, AP8_LIMITS, DIPOLE_NT, GSFC70, JC60, map_track
from radar.erb.output_tables import erb_product_output_tables
from radar.erb.workers import ae8_pool, ae8_workers
from radar.model_registry import source_model_instances_for_config
from radar.pipelines.erb import calculate_erb_pipeline
from radar.shielding.electron_al import ElectronAlRangeEnergyTable, shield_electron_spectrum_primary_through_al
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, shield_proton_spectrum_primary_through_al

PROFILE = MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN


def config(alt=370, inc=97, years=8, profile=PROFILE):
    return CalculationConfig(
        mission=MissionConfig(2020, years), orbit=OrbitConfig.circular(alt, inc),
        methodology=MethodologyConfig(profile=profile),
    )


def test_selection_persistence_audit_and_no_implicit_fallback(monkeypatch):
    cfg = config()
    assert calculation_config_from_snapshot(calculation_config_snapshot(cfg)) == cfg
    model = source_model_instances_for_config(cfg)[2]
    assert isinstance(model, McIlwainAe8Ap8ErbModel)
    assert model.metadata.model_family is SourceModelFamily.AE8_AP8_MCILWAIN
    old = MethodologyProfile.OST_WITH_AE8_AP8_ERB
    assert isinstance(source_model_instances_for_config(config(profile=old))[2], Ae8Ap8ErbModel)
    ost = config(profile=MethodologyProfile.OST_134_1044_2007)
    assert isinstance(source_model_instances_for_config(ost)[2], OstErbModel)
    paths = normative_resource_paths_for_profile
    assert paths(PROFILE) == paths(old) - {
        "erb/igrf14coeffs.txt", "stopping/hze_al_range.csv", "stopping/hze_si_let.csv",
    }
    assert "erb/ost_appendix_a_tables.json" not in paths(PROFILE)
    with pytest.raises(ValueError, match="does not match"):
        calculate_erb_pipeline(ost, model)
    monkeypatch.setitem(sys.modules, "spacepy", None)
    with pytest.raises(RuntimeError, match="no fallback"):
        model.calculate(ErbModelInput(cfg))


def test_sign_sentinel_domain_and_ratio_before_trara_floor():
    L = np.array([-1e31, np.nan, -2., 1., 1.15, 11., 12., 13., 0., 2.])
    B = np.array([4., 1., DIPOLE_NT, 30000., 1., 1., 1., 1., 1., -1e31])
    t = map_track(JC60, L, B)
    assert t.negative_lm_count == 1
    assert np.isnan(t.shell[[0, 1, 8, 9]]).all()
    assert t.shell[2] == 2 and t.ratio[2] == 8
    assert 0 < t.ratio[3] < 1
    assert np.flatnonzero(t.in_range(AP8_LIMITS)).tolist() == [2, 3, 4, 5]
    assert np.flatnonzero(t.in_range(AE8_LIMITS)).tolist() == [2, 5, 6]


def _track(field, *shells):
    return map_track(field, np.array(shells, dtype=float), np.full(len(shells), 100.))


def test_peak_probes_keep_time_weights_and_separate_missing_traces(monkeypatch):
    batches = []

    def trace(samples):
        batches.append(len(samples))
        shell = np.full(len(samples), 1.3 if len(batches) == 1 else 2.)
        if len(batches) > 1:
            shell[0] = np.nan
        return _track(JC60, *shell), _track(GSFC70, *shell)

    monkeypatch.setattr(lm, "historical_tracks", trace)
    monkeypatch.setattr(lm, "historical_peak_track", lambda samples: trace(samples)[0])
    m = McIlwainAe8Ap8ErbModel(anomaly_samples=4, node_samples=3)
    inputs = ErbModelInput(config())
    old = m.calculate(inputs)
    batches.clear()
    new = replace(m, peak_rounds=3).calculate(inputs)
    assert len(batches) == 4
    assert new.integral_spectra == old.integral_spectra
    for i, s in enumerate(new.spectra):
        if i not in (1, 4):
            assert s == old.spectra[i]
            continue
        md = dict(s.transformation_chain[0].parameters)
        assert md["radbelt_peak_extra_samples"] == str(sum(batches[1:]))
        assert md["radbelt_total_samples"] == str(sum(batches))
        assert md["radbelt_invalid_samples"] == "3"
        assert md["radbelt_trace_support"] == "partial_contribution"
        assert np.all(np.asarray(s.y) >= old.spectra[i].y)
        assert np.any(np.asarray(s.y) > old.spectra[i].y)
        assert s.mission_duration_s is None


def test_only_invalid_probe_batches_cannot_clear_inverted_channels():
    class InvertedMap:
        def log_integral_flux_gt_e(self, **kwargs):
            kwargs["trace"].extend([0, 0, 0])
            return (1., 2., 1.)

    def state(shell):
        return lm._evaluate_map(InvertedMap(), _track(JC60, shell), (1., 2., 3.), proton=True)

    result = lm._merge_peak([state(2.), state(np.nan)])
    assert result.unavailable_peak_bins == (0,)
    assert result.count == 1 and len(result.valid) == 2
    assert result.peak.tolist() == [0., 90.]


def test_time_weights_keep_unknown_positions_in_denominator():
    class FlatMap:
        def log_integral_flux_gt_e(self, **kwargs):
            kwargs["trace"].extend([0, 0])
            return (2., 1.)

    def evaluate(weights):
        return lm._evaluate_map(FlatMap(), _track(JC60, np.nan, 2.), (1., 2.),
                                proton=True, weights=np.array(weights))

    state = evaluate([.8, .2])
    assert state.mean_gt.tolist() == pytest.approx([20., 2.])
    assert state.peak.tolist() == [90.]
    meta = dict(lm._coverage([("AP8MIN", state)], np.array([.8, .2]))[0])
    assert meta["radbelt_joint_time_fraction"] == "0.2"
    assert meta["radbelt_regular_time_fractions"] == "0.2"
    assert meta["radbelt_trace_support"] == "partial_contribution"
    for bad in ([1.], [.7, .2], [1., 0.], [1.1, -.1], [1., np.nan]):
        with pytest.raises(ValueError, match="weights"):
            evaluate(bad)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("batch", [1, 3, 17])
def test_map_batches_preserve_left_to_right_sum_and_missing_positions(monkeypatch, weighted, batch):
    class ContrastingMap:
        def log_integral_flux_gt_e(self, *, l_shell, trace, **kwargs):
            trace.extend([0, int(l_shell == 2.), 0])
            return (16. if l_shell == 1. else 0.1, 0., 1.)

    shells = [1., np.nan, 2., 3., 4., 5., 6., 7.]
    weights = np.arange(1., 9.) / 36 if weighted else None
    expected = np.zeros(3)
    for i, shell in enumerate(shells):
        if np.isfinite(shell):
            row = np.array([1e16 if shell == 1 else 10.**.1, 0., 10.])
            expected += row if weights is None else row * weights[i]
    if weights is None:
        expected /= len(shells)
    monkeypatch.setattr(lm, "_MAX_MAP_CELLS", 3 * batch)
    local = np.empty((len(shells), 2))
    state = lm._evaluate_map(ContrastingMap(), _track(JC60, *shells), (1., 2., 3.),
                             proton=True, weights=weights, local=local)
    np.testing.assert_array_equal(state.mean_gt, expected)
    assert np.isneginf(local[1]).all() and (local[state.valid, 1] == -10.).all()
    assert state.rising_pairs == 7 and state.outside_last_row == 1
    assert state.unavailable_peak_bins == (1,)
    assert state.flags[2].tolist() == [1, 1]


def test_coordinate_coverage_does_not_qualify_empty_or_one_sided_contours():
    maps = lm.load_ae8_ap8_radbelt_maps()
    weights = np.array([.1, .2, .3, .4])

    def evaluate(name, field, shells):
        state = lm._evaluate_map(maps[name], _track(field, *shells), (.1, .2),
                                 proton=True, weights=weights)
        return name, state

    low = evaluate("AP8MIN", JC60, (1.3, 6.7, 10.4, 1.3))
    high = evaluate("AP8MAX", GSFC70, (1.3, 1.3, 1.3, 6.7))
    mean = dict(lm._coverage([low, high], weights)[0])
    assert mean["radbelt_trace_support"] == "covered"
    assert mean["radbelt_joint_time_fraction"] == "1"
    assert mean["radbelt_map_support"] == "limited"
    assert mean["radbelt_pairs_empty_rows"] == "1"
    assert mean["radbelt_pairs_one_sided"] == "2"
    assert mean["radbelt_regular_time_fractions"] == "0.1"
    peak = dict(lm._coverage([low], peak=True)[0])
    assert peak["radbelt_edge_peak_bins_zero_based"] == "0"
    assert "radbelt_regular_time_fractions" not in peak
    assert low[1].peak[0] > low[1].regular_peak[0] > 0
    tied = replace(low[1], regular_peak=low[1].peak)
    tied_meta = dict(lm._coverage([("AP8MIN", tied)], peak=True)[0])
    assert "radbelt_edge_peak_bins_zero_based" not in tied_meta
    regular = evaluate("AP8MIN", JC60, (1.3, 1.4, 1.5, 1.6))
    assert dict(lm._coverage([regular], weights)[0])["radbelt_map_support"] == "regular"


def test_known_weights_and_worst_state_are_separate(monkeypatch):
    cfg = config()
    model = McIlwainAe8Ap8ErbModel(anomaly_samples=2, node_samples=1)
    tracks = (_track(JC60, 2., 2.), _track(GSFC70, 2., 2.))
    monkeypatch.setattr(lm, "historical_tracks", lambda _: tracks)
    ref = model.calculate(ErbModelInput(cfg))
    tracks = (tracks[0], _track(GSFC70, np.nan, np.nan))
    actual = model.calculate(ErbModelInput(cfg))
    mean, peak, fluence = actual.spectra[:3]
    assert dict(mean.transformation_chain[0].parameters)["radbelt_trace_support"] == (
        "partial_contribution"
    )
    assert dict(peak.transformation_chain[0].parameters)["radbelt_trace_support"] == "covered"
    assert dict(peak.transformation_chain[0].parameters)["radbelt_required_maps"] == "AP8MIN"
    assert peak.y == ref.spectra[1].y
    assert any(peak.y) and peak.mission_duration_s is None
    np.testing.assert_allclose(mean.y, np.array(peak.y) * (1 - 0.5990777666999002), rtol=1e-12)
    np.testing.assert_allclose(fluence.y, np.array(mean.y) * 8 * ERB_SECONDS_PER_YEAR)
    assert actual.spectra[3:] == ref.spectra[3:]
    assert all(s.completeness is SpectrumCompleteness.INCOMPLETE for s in actual.spectra)
    assert all("erb/igrf14coeffs.txt" not in s.model_reference.dataset_refs for s in actual.spectra)


def test_missing_minimum_cannot_borrow_maximum_for_peak(monkeypatch):
    tracks = (_track(JC60, np.nan), _track(GSFC70, 2.))
    monkeypatch.setattr(lm, "historical_tracks", lambda _: tracks)
    m = McIlwainAe8Ap8ErbModel(anomaly_samples=1, node_samples=1)
    r = m.calculate(ErbModelInput(config()))
    tables = erb_product_output_tables(r.products)
    assert any(r.spectra[0].y) and not any(r.spectra[1].y)
    assert "полный набор карт в 0 из 1" in tables[0].title
    for j in (1, 3, 4, 5):
        assert dict(tables[j].metadata)["radbelt_trace_support"] == "unavailable"
        assert "нули не являются оценкой" in tables[j].title
        assert not any(r.spectra[j].y)


def test_terminal_bin_and_inversion_are_not_absolute_differences(monkeypatch):
    class InvertedMap:
        def log_integral_flux_gt_e(self, *, l_shell, b_over_b0, energies_mev, trace):
            trace.extend([0] * len(energies_mev))
            return (1., 2.) + (0.,) * (len(energies_mev) - 2)

    tracks = (_track(JC60, 2.), _track(GSFC70, 2.))
    monkeypatch.setattr(lm, "historical_tracks", lambda _: tracks)
    monkeypatch.setattr(lm, "load_ae8_ap8_radbelt_maps", lambda: {
        name: InvertedMap() for name in ("AP8MIN", "AP8MAX", "AE8MIN", "AE8MAX")
    })
    m = McIlwainAe8Ap8ErbModel(anomaly_samples=1, node_samples=1)
    r = m.calculate(ErbModelInput(config()))
    assert r.integral_spectra[0].integral_flux_gt_e[:3] == pytest.approx((10., 100., 0.))
    for s, t in zip(r.spectra, erb_product_output_tables(r.products), strict=True):
        assert s.y[0] == 0.
        assert dict(t.metadata)["radbelt_unavailable_bins_zero_based"] == "0"
        assert "недоступные каналы" in t.title
        assert s.y[1] * (s.bin_edges[2] - s.bin_edges[1]) == pytest.approx(100 * (s.mission_duration_s or 1.))


@pytest.mark.parametrize("index,table_type,transport", [
    (0, ProtonAlRangeEnergyTable, shield_proton_spectrum_primary_through_al),
    (3, ElectronAlRangeEnergyTable, shield_electron_spectrum_primary_through_al),
])
def test_native_bins_conserve_supported_flux_through_al(monkeypatch, index, table_type, transport):
    tracks = (_track(JC60, 2.), _track(GSFC70, 2.))
    monkeypatch.setattr(lm, "historical_tracks", lambda _: tracks)
    m = McIlwainAe8Ap8ErbModel(anomaly_samples=1, node_samples=1)
    s = m.calculate(ErbModelInput(config())).spectra[index]
    assert s.bin_edges is not None
    # R(E)=E, so 0.25 g/cm² moves all source intervals left by 0.25 MeV.
    # The last (short) interval must contribute even beyond its centre.
    s = replace(s, x=(1.5, 3., 4.25), bin_edges=(1., 2., 4., 4.5), y=(2., 5., 8.))
    table = table_type(energy_mev=(1., 3., 6.), range_g_cm2=(1., 3., 6.),
                       stopping_mev_cm2_g=(1., 1., 1.))
    for thickness in (0., .25):
        out = transport(spectrum=s, table=table, thickness_g_cm2=thickness, reconstruct_bins=True)
        assert out.bin_edges == s.bin_edges
        assert out.y == pytest.approx((2.75, 5.375, 4.) if thickness else s.y)
        assert out.integral_conserved() == pytest.approx(16. - 2. * thickness)
    with pytest.raises(ValueError, match="in-domain"):
        s.integral_over_bins(1., 4.51)


@pytest.mark.parametrize("mode", [AssessmentMode.PEAK, AssessmentMode.CUMULATIVE])
def test_mode_specific_coverage_survives_shielding(monkeypatch, mode):
    c = config()
    c = replace(c, shielding=replace(c.shielding, thicknesses_g_cm2=(.1, 1.)))
    if mode is AssessmentMode.PEAK:
        c = replace(c, assessment_mode=mode, dose_quantity=DoseQuantity.DOSE_RATE,
                    dose_unit=Unit.RAD_PER_SECOND)
    model = McIlwainAe8Ap8ErbModel(anomaly_samples=2, node_samples=1)
    tracks = (_track(JC60, 2., np.nan), _track(GSFC70, 2., 2.))
    monkeypatch.setattr(lm, "historical_tracks", lambda _: tracks)
    result = calculate_erb_pipeline(c, model)
    assert result.shielded_products
    for p in result.shielded_products:
        assert p.spectrum.assessment_mode is mode
        assert p.spectrum.completeness is SpectrumCompleteness.INCOMPLETE
    for table in result.calculation_result.output_tables:
        md = dict(table.metadata)
        assert md["radbelt_trace_support"] == "partial_contribution"
        assert md["radbelt_map_support"] == "limited"
        assert int(md["radbelt_pairs_no_trace"]) > 0
        assert ("radbelt_regular_time_fractions" in md) == (mode is AssessmentMode.CUMULATIVE)
        assert "неполное покрытие карт" in table.title
        assert md["radbelt_spacepy_version"] == "0.8.0"
    with pytest.raises(ValueError):
        result.production_release_products()


CONTROL_CASES = (
    (370, 97, 8, 4.380187060087266, 174.2767458368, 44780.64770663, (1506, 1498, 1124)),
    (500, 98, 10, 19.09156350676, 773.1649904588, 90634.33370023, (1528, 1522, 1164)),
    (36000, 0, 10, 0., 3557837.297165, 38644072.23420, (1800, 1800, 1800)),
    (42000, 51.7, 3, 0., 9118.377660573, 7293093.013618, (933, 935, 1052)),
)


def test_sampling_transport_matches_direct_operator_for_both_modes(monkeypatch):
    from scripts import check_ae8_transport as al

    tracks = (_track(JC60, 2.), _track(GSFC70, 2.))
    monkeypatch.setattr(lm, "historical_tracks", lambda _: tracks)
    model = McIlwainAe8Ap8ErbModel(anomaly_samples=1, node_samples=1)
    _, peak, fluence = model.calculate(ErbModelInput(config())).spectra[:3]
    tables = al.load_normative_shielding_tables(include_hze=False)
    grid = dict(x=(2., 12., 50.), bin_edges=(1., 5., 25., 100.))
    a = replace(peak, **grid, y=(1., 0., 2.))
    b = replace(fluence, **grid, y=(0., 2.e7, 1.e8))
    matrix = al._response(a, .01, tables)
    for spectrum in (a, b):
        assert al._behind(spectrum, 0., tables, ()).y == spectrum.y
        out = al._behind(spectrum, .01, tables, matrix)
        direct = al.protons(spectrum=spectrum, tables=tables, thickness_g_cm2=.01)
        assert any(direct.secondary.y)
        assert out.bin_edges and out.bin_edges[0] == 0.01
        assert out.bin_edges[-4:] == spectrum.bin_edges
        assert any(direct.secondary.y[:-3])
        np.testing.assert_allclose(al._fold(spectrum, matrix), direct.secondary.y, rtol=1e-10)
        np.testing.assert_allclose(out.y, direct.total.y, rtol=1e-10)


@pytest.mark.skipif(find_spec("spacepy") is None, reason="optional local SpacePy/IRBEM")
def test_local_fields_and_integral_replay(tmp_path):
    # Windows libgfortran can fail at DLL load after pytest redirects the
    # process file descriptors. Check all cases in one clean interpreter.
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, SPACEPY=str(tmp_path), PYTHONPATH=src)
    run = subprocess.run(
        [sys.executable, __file__], stdin=subprocess.DEVNULL, capture_output=True,
        env=env, timeout=120,
    )
    assert run.returncode == 0, run.stderr.decode(errors="replace")
    assert b"four offline replays passed" in run.stdout


def _check_case(alt, inc, years, p10, p_band, e_band, retained):
    # SpacePy 0.8.0 + aep8 1.1.2 replay on equal GEO positions, no Rust or IRENE mask.
    import spacepy
    import hashlib
    from spacepy.irbempy import irbemlib

    original = spacepy.config["ncpus"]
    cfg = config(alt, inc, years)
    model = McIlwainAe8Ap8ErbModel(anomaly_samples=50, node_samples=36)
    r = model.calculate(ErbModelInput(cfg))
    assert spacepy.config["ncpus"] == original
    md = dict(r.method_metadata)
    digest = hashlib.sha256(Path(irbemlib._name).read_bytes()).hexdigest()
    assert md["radbelt_irbem_sha256"] == digest
    assert all(dict(t.metadata)["radbelt_irbem_sha256"] == digest
               for t in erb_product_output_tables(r.products))
    assert md["radbelt_ap8max_field"] == GSFC70
    assert md["radbelt_ae8max_field"] == md["radbelt_ap8min_field"] == JC60
    assert tuple(int(md[f"radbelt_{k}_retained"]) for k in ("ap8min", "ap8max", "ae8min")) == retained
    assert r.integral_spectra[0].integral_flux_gt_e[20] == pytest.approx(p10, rel=1e-10, abs=0)
    for i, band in enumerate((p_band, e_band)):
        mean, peak, fluence = r.spectra[i*3:i*3+3]
        integral = r.integral_spectra[i]
        assert mean.bin_edges == peak.bin_edges == fluence.bin_edges == integral.energies_mev
        assert mean.integral_conserved() == pytest.approx(band, rel=1e-10)
        assert integral.energies_mev[-1] == (300. if i == 0 else 7.)
        assert peak.mission_duration_s is None
        assert mean.y @ np.diff(integral.energies_mev) == pytest.approx(band, rel=1e-10)
        np.testing.assert_allclose(fluence.y, np.array(mean.y) * years * ERB_SECONDS_PER_YEAR)
        assert mean.model_reference.version == "ae8_ap8_radbelt_mcilwain_v6"


def _check_low_l_orbit():
    # NASA RADBELT 0.1.8 core.aep8 at the same quantized JC60 / GSFC70
    # coordinates. Count longitudes with F(>5) - F(>30) > 0, not peak bins.
    heights = (300, 400, 500, 700, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2400, 2800)
    samples = tuple(point for h in heights for point in lm.sample_erb_orbit_grid(
        perigee_km=h, apogee_km=h, inclination_deg=0.,
        anomaly_samples=1, node_samples=60,
    ).samples)
    fields = lm.historical_tracks(samples)
    maps = lm.load_ae8_ap8_radbelt_maps()
    for name, field, valid300, counts, mean1600 in (
        ("AP8MIN", fields[0], 52, [0, 0, 0, 10, 14, 37, 45, 57, 60, 60, 60, 60, 60], 3884.043966674805),
        ("AP8MAX", fields[1], 50, [0, 0, 0, 9, 14, 30, 43, 52, 60, 60, 60, 60, 60], 3639.004369099935),
    ):
        local = np.empty((len(samples), 1))
        state = lm._evaluate_map(maps[name], field, (5., 30.), proton=True, local=local)
        assert state.valid[:60].sum() == valid300 and state.valid[60:].all()
        assert np.all(field.shell[:heights.index(2400)*60] < 1.5)
        band = 25 * local.reshape(-1, 60)
        assert np.sum(band > 0, axis=1).tolist() == counts
        assert band[heights.index(1600)].mean() == pytest.approx(mean1600, rel=2.e-6)


if __name__ == "__main__":
    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            raise RuntimeError(f"Network use in historical replay: {event}")

    sys.addaudithook(offline)
    for case in CONTROL_CASES:
        _check_case(*case)
    _check_low_l_orbit()
    # Real JC60/GSFC70 and four maps. Split inside a cache-sized block
    # and keep the last short slice, the original point order and all flags.
    model = McIlwainAe8Ap8ErbModel(anomaly_samples=37, node_samples=31, peak_rounds=1)
    inputs = ErbModelInput(config())
    with ae8_workers(1):
        reference = model.calculate(inputs)
    with ae8_workers(2):
        assert model.calculate(inputs) == reference
    assert ae8_pool() is None
    print("four offline replays passed")
