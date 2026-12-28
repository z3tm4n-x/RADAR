"""Cross-check M3 against raw contour records and independent quadrature."""
from dataclasses import replace
from math import cos, pi
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

from radar.erb import irbem, mcilwain as lm, radbelt
from radar.erb.model import ErbModelInput
from radar.core.project import MissionConfig
from scripts.check_irene_full import _setup
from scripts.check_irene_m3 import compare, probe_times, reduce_rows
from test_ae8_ap8_mcilwain import config


def test_native_contour_transitions_on_all_four_maps():
    # Parse layer and row lengths directly from the flattened records. At the
    # last populated L a nonempty left row is not a one-sided extrapolation.
    layers = count = 0
    reversed_rows = []
    for name, table in lm.load_ae8_ap8_radbelt_maps().items():
        values = table.map_values
        start = 0
        while values[start]:
            layers += 1
            rows = []
            j = start+2
            while j < start + values[start]:
                rows.append((values[j+1], values[j] >= 4))
                j += values[j]
            assert j == start + values[start]
            count += len(rows)
            for (lo, _), (hi, _) in zip(rows, rows[1:]):
                if lo >= hi:
                    reversed_rows.append((name, values[start+1], lo, hi))
            # TRARA stops at the FIRST greater row in file order. Sorting changes
            # the branch in layer 31999 of AE8MIN even though both rows are empty.
            for il in {x+d for x, _ in rows for d in (-1, 0, 1)}:
                if not 0 <= il < int(15.6 * table.descriptor[4]):
                    continue
                k = next(i for i, (x, _) in enumerate(rows) if x > il)
                lo, left = rows[k-1]
                _, right = rows[k]
                _, flags = table._trara2(start=start+3, il=il, ib=0)
                assert bool(flags & radbelt.EMPTY_ROWS) == (not left and not right)
                assert bool(flags & radbelt.ONE_SIDED) == (
                    (not left and right) or (left and not right and il != lo)
                )
            start += values[start]
    assert (layers, count) == (76, 2841)
    assert reversed_rows == [("AE8MIN", 31999, 5647, 5040)]


@pytest.mark.parametrize("proton", [True, False])
def test_nextafter_either_side_of_irbem_bounds(proton):
    limits = irbem.AP8_LIMITS if proton else irbem.AE8_LIMITS
    lo, hi = limits
    track = irbem.map_track(irbem.JC60, np.array([
        np.nextafter(lo, 0), lo, np.nextafter(lo, hi), np.nextafter(hi, lo), hi,
        np.nextafter(hi, np.inf), -lo, -1e31, np.nan,
    ]), np.ones(9))
    np.testing.assert_array_equal(track.in_range(limits), [0, 1, 1, 1, 1, 0, 1, 0, 0])


def test_elliptic_partial_time_and_solar_weight(monkeypatch):
    cfg = replace(config(), mission=MissionConfig(2026, 5),
                  orbit=_setup("HEO")[0].orbit)
    n = 12
    a = 6371.2 + (39700 + 500)/2
    ecc = (39700 - 500) / (2*a)
    weights = np.array([quad(
        lambda v: (1-ecc**2)**1.5 / (2*pi*(1+ecc*cos(v))**2),
        (2*i-1)*pi/n, (2*i+1)*pi/n,
    )[0] for i in range(n)])
    assert weights.sum() == pytest.approx(1., abs=1e-14)
    # Disjoint support: neither map may give its unknown interval to the other.
    min_valid = np.arange(n) != n//2
    max_valid = ~min_valid
    jc = irbem.map_track(irbem.JC60, np.where(min_valid, 2., np.nan), np.ones(n))
    gs = irbem.map_track(irbem.GSFC70, np.where(max_valid, 2., np.nan), np.ones(n))
    monkeypatch.setattr(lm, "historical_tracks", lambda _: (jc, gs))
    model = lm.McIlwainAe8Ap8ErbModel(anomaly_samples=n, node_samples=1, true_anomaly=True)
    result = model.calculate(ErbModelInput(cfg))
    f = (np.mean([82., 55.1, 34.5, 21.3, 11.7])-7.1)/(107.4-7.1)
    assert float(dict(result.method_metadata)["solar_fraction_max"]) == pytest.approx(f, rel=1e-11)
    maps = lm.load_ae8_ap8_radbelt_maps()
    for index, (prefix, peak_map) in enumerate((("AP8", "AP8MIN"), ("AE8", "AE8MAX"))):
        mean, peak, fluence = result.spectra[index*3:index*3+3]
        edges = np.asarray(mean.bin_edges)

        def at(shell_map):
            logs = maps[shell_map].log_integral_flux_gt_e(
                l_shell=2., b_over_b0=1., energies_mev=edges,
            )
            return np.array([10**x if x > 0 else 0. for x in logs])

        hi = max_valid if index == 0 else min_valid
        total = ((1-f) * weights[min_valid].sum() * at(prefix+"MIN")
                 + f * weights[hi].sum() * at(prefix+"MAX"))
        expected = np.maximum(0., -np.diff(total)/np.diff(edges))
        assert np.any(expected > 0)
        np.testing.assert_allclose(mean.y, expected, rtol=2e-11)
        np.testing.assert_allclose(fluence.y, expected * 157788000, rtol=2e-11)
        np.testing.assert_allclose(peak.y, np.maximum(0., -np.diff(at(peak_map))/np.diff(edges)))
        params = dict(fluence.transformation_chain[0].parameters)
        assert params["radbelt_trace_support"] == "partial_contribution"
        assert float(params["radbelt_joint_time_fraction"]) == pytest.approx(weights[hi & min_valid].sum())


def test_identity_follows_selected_binary_or_fails(tmp_path, monkeypatch):
    from hashlib import sha256
    selected = tmp_path / "chosen"
    selected.write_bytes(b"fixture")
    loader = SimpleNamespace(irbemlib=SimpleNamespace(_name=str(selected)))
    monkeypatch.setattr(irbem, "historical_modules", lambda: (None, None, loader, None))
    assert irbem.irbem_binary_sha256() == sha256(b"fixture").hexdigest()
    loader.irbemlib._name = "unresolved.dll"
    with pytest.raises(irbem.IrbemError):
        irbem.irbem_binary_sha256()


@pytest.mark.parametrize("when", ["fields", "probes"])
def test_ae8_rejects_mixed_irbem_binaries(monkeypatch, when):
    def track(field, size, version):
        samples = irbem.map_track(field, np.full(size, 2.), np.full(size, 100.))
        return replace(samples, irbem_sha256=version * 64)

    def fields(samples):
        return (track(irbem.JC60, len(samples), "1"),
                track(irbem.GSFC70, len(samples), "2" if when == "fields" else "1"))

    monkeypatch.setattr(lm, "historical_tracks", fields)
    monkeypatch.setattr(lm, "historical_peak_track", lambda s: track(irbem.JC60, len(s), "2"))
    model = lm.McIlwainAe8Ap8ErbModel(anomaly_samples=4, node_samples=3, peak_rounds=1)
    with pytest.raises(ValueError, match="IRBEM"):
        model.calculate(ErbModelInput(config()))


def test_irene_reduction_is_row_first_for_peaks_and_preserves_partial_cell():
    rows = np.array([[8., 0.], [0., 4.]])
    peak, fluence = reduce_rows([1., 3.], [1., 2., 3.], rows, np.array([4., .25]))
    np.testing.assert_array_equal(peak, [8, 4, 4])
    np.testing.assert_array_equal(fluence, [32, 16.5, 1])
    extra, no_time = reduce_rows([1., 3.], [1., 2., 3.], rows * 10)
    assert extra[1] > peak[1] and no_time is None
    with pytest.raises(ValueError):
        compare([1, 0], [1, 1e-40])
    with pytest.raises(ValueError):
        reduce_rows([1., 3.], [1., 3.], rows, np.array([4., 0.]))


def test_probe_boundaries_use_midnight_and_global_neighbours():
    mid = np.array([5., 8., 86390.])
    samples, utc = probe_times(mid, [0, 2], 86401.)
    assert utc == 2 and {86400.5, 86399.5} <= set(samples)
    assert samples.min() == .625 and samples.max() < 86401.
    assert 8. + (86390.-8.)/8 in samples
