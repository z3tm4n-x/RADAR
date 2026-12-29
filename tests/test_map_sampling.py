"""Adaptive McIlwain sampling. No installation of the external field solver required."""

from dataclasses import replace
from math import pi, tau

import numpy as np
import pytest

from radar.erb import ErbModelInput, mcilwain
from radar.erb.irbem import GSFC70, JC60, Track
from radar.erb.map_sampling import longitude_ring, probe_contours, shared_contours
from radar.shielding.mission_grids import mission_source_models
from scripts.stage410_checks import observe
from scripts.stage410_plan import Case


@pytest.fixture(scope="module")
def maps():
    return mcilwain.load_ae8_ap8_radbelt_maps()


def pair(points):
    sizes = np.ones(len(points))
    return Track(JC60, 2 * sizes, sizes, 0), Track(GSFC70, 2 * sizes, sizes, 0)


def test_constant_cell_stops_after_first_mesh(maps):
    tracks, weights = longitude_ring(600, 4, maps, pair)
    assert len(tracks[0].shell) == len(tracks[1].shell) == 16
    np.testing.assert_array_equal(weights, np.full(16, 1 / 16))


def test_longitude_wrap_and_partial_coverage_preserve_full_time(maps):
    seen = []

    def trace(points):
        assert all(p.theta_rad == pi / 2 for p in points)
        seen.extend(p.longitude_rad for p in points)
        a, b = pair(points)
        # Only the second historical field changes. Its valid arc straddles zero.
        support = np.array([min(p.longitude_rad, tau - p.longitude_rad) < tau / 9 for p in points])
        return a, replace(b, shell=np.where(support, 2.0, np.nan))

    (_, track), weights = longitude_ring(600, 4, maps, trace)
    assert 16 < len(seen) == len(set(seen)) < 1024
    assert min(seen) == 0 and max(seen) < tau
    assert weights.sum() == pytest.approx(1) and np.all(weights > 0)
    assert weights[np.isfinite(track.shell)].sum() == pytest.approx(2 / 9, abs=1 / 1024)
    ordered = np.sort(seen)
    spans = np.diff(np.r_[ordered, tau]) / tau
    np.testing.assert_allclose(weights, (spans + np.roll(spans, 1)) / 2)


def test_ring_rejects_mixed_binaries(maps):
    def trace(points):
        a, b = pair(points)
        return a, replace(b, irbem_sha256="changed")

    with pytest.raises(ValueError, match="IRBEM"):
        longitude_ring(600, 4, maps, trace)


@pytest.mark.parametrize("inclination", [0.0, 180.0])
def test_equatorial_model_records_all_batches_and_bounds_coprime_grid(monkeypatch, inclination):
    cfg = Case("EQ600", "8", "peak").expected()
    cfg = replace(cfg, orbit=replace(cfg.orbit, inclination_deg=inclination))
    model = replace(mission_source_models(cfg)[2], anomaly_samples=11, node_samples=7)
    batches = []

    def trace(points):
        batches.append(len(points))
        a, b = pair(points)
        return replace(a, shell=np.array([2.0 if p.longitude_rad < pi else 2.1 for p in points])), b

    monkeypatch.setattr(mcilwain, "historical_tracks", trace)
    with observe() as (_, tracks):
        result = model.calculate(ErbModelInput(cfg))
    assert batches[0] == 4 * 3 * 11 and len(batches) > 1
    assert [t["points"] for t in tracks] == [sum(batches)] * 2
    meta = dict(result.method_metadata)
    assert meta["radbelt_grid"] == f"ring:{sum(batches)}"
    assert meta["radbelt_mean_weighting"] == "periodic_arc_length"
    assert "radbelt_peak_extra_samples" not in meta


def test_narrow_electron_strip_is_retraced_across_both_periodic_edges(maps):
    table = maps["AE8MAX"]
    target = 1 + 2560.5 / 1024
    assert (4.0, 8819 / 2100, target) in shared_contours(table)
    assert shared_contours(maps["AP8MIN"]) == []

    def track(ratios):
        return Track(JC60, np.full(len(ratios), 4.12), np.array(ratios), 0)

    angles = []

    def trace(points):
        angles.extend(points)
        return track([3.49 + 0.02 * min(x, tau - x) / pi for x, y in points])

    initial = track([3.49, 3.51] * 2)
    assert probe_contours(initial, 2, table, trace) == len(angles)
    assert all(0 <= x < tau and 0 <= y < tau for x, y in angles)
    hits = [(x, y) for x, y in angles if 3.49 + 0.02 * min(x, tau - x) / pi == pytest.approx(target)]
    assert {0, pi, pi / 2, 1.5 * pi}.issubset({y for x, y in hits})
    assert min(x for x, y in hits) < pi < max(x for x, y in hits)


def test_real_model_only_adds_contour_probes_to_peak(monkeypatch):
    cfg = Case("HE270", "8", "peak").expected()
    base = mission_source_models(cfg)[2]
    assert base.adaptive_sampling
    model = replace(base, anomaly_samples=4, node_samples=3, peak_rounds=1)

    def trace(points):
        a, b = pair(points)
        return replace(a, shell=np.full(12, 4.12), ratio=np.tile([3.49, 3.51], 6)), b

    def peak(points):
        a, _ = pair(points)
        return replace(a, shell=np.full(len(points), 4.12), ratio=np.full(len(points), 3.5004))

    monkeypatch.setattr(mcilwain, "historical_tracks", trace)
    monkeypatch.setattr(mcilwain, "historical_peak_track", peak)
    inputs = ErbModelInput(cfg)
    old = replace(model, adaptive_sampling=False).calculate(inputs)
    new = model.calculate(inputs)
    assert int(dict(new.method_metadata)["radbelt_contour_probes"]) > 0
    assert new.integral_spectra == old.integral_spectra
    for p, q in zip(old.products, new.products, strict=True):
        if p.kind.value != "maximum_flux":
            assert p.spectrum == q.spectrum
