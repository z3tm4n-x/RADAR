"""Offline tests for the full-duration Mean operator, not the ten-turn preview."""

from dataclasses import replace

import numpy as np
import pytest

from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.types import AssessmentMode, DoseQuantity, SpectrumCompleteness
from radar.core.units import Unit
from radar.erb import ErbModelInput, irene, irene_mission
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene_io import IreneSamples
from radar.erb.output_tables import erb_product_output_tables


def _config():
    return CalculationConfig(
        mission=MissionConfig(2026, 1),
        orbit=OrbitConfig.circular(35786, 0),
        methodology=MethodologyConfig(profile=DEFAULT_ENGINEERING_PROFILE),
        irene_full_mission=True,
    )


def _sample(y):
    # Missing Lm at a single pitch angle must not veto an omnidirectional row.
    return IreneSamples(y, np.full(len(y), -1e31), np.ones(len(y), bool), "a" * 64, "b" * 64)


def test_utc_discontinuity_updates_peak_only_after_row_interpolation():
    day = 86400.0
    coarse = irene._utc_peak_times(2 * day)
    fine = irene._utc_peak_times(2 * day, 0.5)
    np.testing.assert_array_equal(coarse, [day - 1, day + 1, 2 * day - 1])
    assert not np.intersect1d(coarse, fine).size
    assert len(irene._utc_peak_times(5 * ERB_SECONDS_PER_YEAR)) == 3652
    assert len(irene._utc_peak_times(day - 1)) == 0
    acc = irene._MissionIntegral((1., 2.), (1., 1.5, 2.))
    acc.observe(_sample(np.array([[1., 1.]])), np.array([2 * day]))
    hashes = (acc.flux_files.hexdigest(), acc.adiabat_files.hexdigest())
    probe = _sample(np.array([[8., 0.], [0., 6.], [2., 2.]]))
    winners = acc.probe(probe, coarse)
    np.testing.assert_array_equal(winners, [0, 0, 1])
    np.testing.assert_array_equal(acc.peak, [8, 4, 6])
    np.testing.assert_array_equal(acc.fluence, [2 * day] * 3)
    assert acc.rows == acc.diagnostics["lm_fill_90"] == 1
    assert hashes == (acc.flux_files.hexdigest(), acc.adiabat_files.hexdigest())
    with pytest.raises(ValueError, match="IRENE"):
        acc.probe(probe, coarse[:-1])
    with pytest.raises(ValueError, match="IRENE"):
        acc.probe(_sample(np.full((3, 2), np.nan)), coarse)


@pytest.mark.parametrize("cut", [1, 2, 3, 4, 5])
def test_peak_intervals_do_not_depend_on_block_edges_or_energy_ties(cut):
    # Unequal cell widths and a clipped tail: the two sides are not symmetric.
    widths = np.array([4., 4., 20., 2., 1.])
    times = np.cumsum(widths) - widths / 2
    y = np.array([[0., 0.], [6., 0.], [6., 4.], [0., 8.], [0., 1.]])
    acc = irene._MissionIntegral((1., 3., 4.), (1., 2., 3., 4.))
    for i in range(0, len(times), cut):
        sl = slice(i, i + cut)
        acc.observe(_sample(np.c_[y[sl], np.zeros(len(y[sl]))]), widths[sl], times[sl])
    np.testing.assert_array_equal(acc.peak, [6., 5., 8., 0.])
    np.testing.assert_array_equal(acc.brackets.triples[:3],
                                  [times[0:3], times[1:4], times[2:5]])
    assert np.isnan(acc.brackets.triples[-1]).all()
    extra = irene._mission_peak_times(31., [acc.brackets])
    expected = np.concatenate([np.linspace(a, b, 9)[1:-1] for a, b in zip(times, times[1:])])
    np.testing.assert_array_equal(extra, expected)
    before = acc.fluence.copy()
    # Peak at the quarter point between 6 and 18, missed by the midpoints.
    probes = np.zeros((len(extra), 3))
    probes[extra == 9, 0] = 15.
    acc.probe(_sample(probes), extra)
    np.testing.assert_array_equal(acc.peak, [15., 7.5, 8., 0.])
    np.testing.assert_array_equal(acc.fluence, before)


def test_empty_mission_map_adds_only_utc_probes():
    acc = irene._MissionIntegral((1., 2.), (1., 2.))
    acc.observe(_sample(np.zeros((1, 2))), np.array([86400.]), np.array([43200.]))
    np.testing.assert_array_equal(irene._mission_peak_times(86400., [acc.brackets]), [86399.])
    with pytest.raises(ValueError, match="midpoint"):
        acc.observe(_sample(np.zeros((1, 2))), np.array([1.]), np.array([43200.]))


def test_full_duration_is_explicit_and_never_uses_preview_sampling(monkeypatch):
    monkeypatch.setattr(irene, "run_irene", lambda *a, **k: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="ten-orbit"):
        irene.IreneErbModel().calculate(ErbModelInput(_config()))
    with pytest.raises(ValueError, match="explicit"):
        irene.IreneMissionErbModel().calculate(
            ErbModelInput(replace(_config(), irene_full_mission=False))
        )
    with pytest.raises(ValueError, match="time cells"):
        irene.IreneMissionErbModel(steps_per_orbit=10)
    for bad in (-1, 0, True, 400001):
        with pytest.raises(ValueError, match="block size"):
            irene.IreneMissionErbModel(block_rows=bad)


@pytest.mark.parametrize("mode", list(AssessmentMode))
def test_mission_cells_weight_the_tail_and_interpolate_before_peak(monkeypatch, mode):
    cfg = _config()
    if mode is AssessmentMode.PEAK:
        cfg = replace(
            cfg,
            assessment_mode=mode,
            dose_quantity=DoseQuantity.DOSE_RATE,
            dose_unit=Unit.RAD_PER_SECOND,
        )
    calls = []

    def run(p, ap, ae, *, home):
        assert ap == irene.AP9_KNOTS_MEV and ae == irene.AE9_KNOTS_MEV
        assert home is None
        calls.append(p[:, 0])
        # A linear function of mission time is integrated exactly by midpoint
        # cells, including the last fractional cell. Construct conflicting
        # spectral maxima at the first two AP9 knots on opposite ends of time.
        t = (p[:, 0] - 61041.0) * 86400 / ERB_SECONDS_PER_YEAR
        yp = np.zeros((len(t), len(ap)))
        yp[:, 0], yp[:, 1] = 1 - t, t
        ye = np.repeat((3 * t)[:, None], len(ae), axis=1)
        return _sample(yp), _sample(ye)

    monkeypatch.setattr(irene, "run_irene", run)
    result = irene.IreneMissionErbModel(block_rows=3000).calculate(ErbModelInput(cfg))
    probes = (calls.pop() - 61041.0) * 86400
    expected = (np.arange(1, 366)[:, None] * 86400 + [-1, 1]).ravel()
    assert len(probes) == len(expected) + 2 * 14
    assert np.all(np.diff(probes) > 0) and 0 < probes[0] < probes[-1] < ERB_SECONDS_PER_YEAR
    for instant in expected:
        assert np.min(np.abs(probes - instant)) < 1e-6
    times = (np.concatenate(calls) - 61041.0) * 86400 / ERB_SECONDS_PER_YEAR
    peak_times = np.r_[times, probes / ERB_SECONDS_PER_YEAR]
    meta = dict(result.method_metadata)
    assert len(calls) == int(meta["irene_blocks"]) == 4
    assert len(times) == int(meta["irene_total_samples"]) == 9525
    assert np.all(np.diff(times) > 0) and 0 < times[0] < times[-1] < 1
    assert meta["irene_window"] == "full_mission"
    assert float(meta["irene_tail_seconds"]) == pytest.approx(29361.79228364, abs=1e-5)
    assert float(meta["irene_quadrature_weight_sum_s"]) == pytest.approx(
        ERB_SECONDS_PER_YEAR, abs=1e-6
    )
    assert int(meta["AP9_irene_lm_fill_90"]) == len(times)
    assert all(s.completeness is SpectrumCompleteness.INCOMPLETE for s in result.spectra)
    mp, pp, fp, me, pe, fe = result.spectra
    frac = (pp.x[1] - 0.1) / 0.1
    assert 0 < frac < 1
    assert pp.y[1] == pytest.approx(max((1 - peak_times) * (1 - frac) + peak_times * frac))
    assert pp.y[1] < min(pp.y[0], pp.y[pp.x.index(0.2)])
    assert mp.y[1] == pytest.approx(0.5, abs=1e-12)
    assert fp.y[1] == pytest.approx(0.5 * ERB_SECONDS_PER_YEAR, rel=1e-12)
    np.testing.assert_allclose(me.y, 1.5, rtol=1e-12)
    np.testing.assert_allclose(fe.y, 1.5 * ERB_SECONDS_PER_YEAR, rtol=1e-12)
    np.testing.assert_allclose(pe.y, 3 * peak_times.max(), rtol=1e-12)
    for spectrum in (mp, pp, fp, me, pe, fe):
        params = dict(spectrum.transformation_chain[0].parameters)
        if spectrum is pp or spectrum is pe:
            assert params["irene_peak_extra_samples"] == str(len(probes))
            assert params["irene_peak_subdivisions"] == "8"
            assert params["irene_peak_extra_weight_s"] == "0"
            assert params["irene_peak_lm_fill_90"] == str(len(probes))
        else:
            assert "irene_peak_method" not in params
    assert pe.mission_duration_s is pp.mission_duration_s is None
    assert fp.mission_duration_s == fe.mission_duration_s == ERB_SECONDS_PER_YEAR
    assert fp.y_unit is fe.y_unit is Unit.DIFFERENTIAL_FLUENCE
    assert pe.y_unit is pp.y_unit is Unit.DIFFERENTIAL_FLUX
    for table in erb_product_output_tables(result.products):
        assert "весь САС" in table.title and "10 витков" not in table.title


@pytest.mark.parametrize("fault", ["gap", "overlap", "no_tail", "invalid_weight", "flux"])
def test_missing_or_invalid_mission_rows_abort_without_rescaling(monkeypatch, fault):
    def cells(orbit, epoch, seconds, *, block_rows):
        for i in range(2):
            if i and fault == "no_tail":
                break
            t = (i + 0.5) * seconds / 2
            if i:
                t += {"gap": 1.0, "overlap": -1.0}.get(fault, 0.0)
            p = np.array([[epoch + t / 86400, 1.0, 2.0, 3.0]])
            dt = np.array([seconds / 2 if fault != "invalid_weight" else 0.0])
            yield irene_mission.MissionBlock(p, dt)

    def run(p, ap, ae, *, home):
        n = 0 if fault == "flux" else 1
        return _sample(np.ones((n, len(ap)))), _sample(np.ones((1, len(ae))))

    monkeypatch.setattr(irene_mission, "mission_blocks", cells)
    monkeypatch.setattr(irene, "run_irene", run)
    with pytest.raises(ValueError, match="IRENE"):
        irene.IreneMissionErbModel().calculate(ErbModelInput(_config()))
