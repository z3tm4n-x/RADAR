"""IRENE window audit: no distribution or executable required."""

from types import SimpleNamespace

import numpy as np
import pytest

from radar.core.units import Unit
from radar.erb.irene import _peak_ticks, _period
from scripts import check_irene_windows as audit


@pytest.mark.parametrize("complete", [1831, 3681, 28455])
def test_draws_span_the_mission_without_reusing_the_start(complete):
    turns = audit.distributed_turns(complete)
    assert turns == audit.distributed_turns(complete)
    assert len(set(turns)) == 20
    assert min(turns) >= 10
    for i, t in enumerate(turns):
        assert i * complete // 20 <= t < (i + 1) * complete // 20
    with pytest.raises(ValueError):
        audit.distributed_turns(200)


def test_disjoint_orbits_keep_both_sides_of_gap_without_refining_outside():
    rows = np.array([[0.0], [1.0], [2.0], [0.0]])
    ticks = _peak_ticks(rows, block_starts=(4, 20))
    assert 6 * 8 in ticks and 20 * 8 in ticks
    assert np.all(((4 * 8 <= ticks) & (ticks <= 6 * 8)) | ((20 * 8 <= ticks) & (ticks <= 22 * 8)))
    assert not np.any(ticks % 8 == 4)
    for starts in ((), (-1,), (1, 2), (5, 1), (0, 1, 2)):
        with pytest.raises(ValueError):
            _peak_ticks(rows, block_starts=starts)


def test_sparse_midpoints_include_elapsed_time_and_rotation():
    orbit = audit.STAGE4_REFERENCE_SCENARIOS[0].orbit
    p = audit.midpoints(orbit, 4, (0, 1000))
    assert (p[4, 0] - p[0, 0]) * 86400 == pytest.approx(1000 * _period(orbit))
    assert not np.allclose(p[:4, 1:], p[4:, 1:])
    _, first = audit.irene_trajectory(orbit, 4, audit.EPOCH_MJD)
    np.testing.assert_allclose(p[:4], first[:4], rtol=0, atol=1e-9)


def test_fixed_geo_changes_coordinates_not_times(monkeypatch):
    orbit = next(c.orbit for c in audit.STAGE4_REFERENCE_SCENARIOS if c.name == "GEO")
    p = audit.midpoints(orbit, 4, (0, 1000))
    captured = []
    monkeypatch.setattr(audit, "fetch", captured.append)
    audit.fixed_geo(p)
    (fixed,) = captured
    np.testing.assert_array_equal(fixed[:, 0], p[:, 0])
    np.testing.assert_allclose(fixed[:, 1], np.linalg.norm(p[:, 1:], axis=1))
    assert np.all(fixed[:, 2:] == 0) and np.any(p[:, 2:] != 0)


def test_weight_only_midpoints_and_combine_envelopes_before_integrating():
    orbit = audit.STAGE4_REFERENCE_SCENARIOS[0].orbit

    def constant(size, value):
        return {s: np.full((size, len(g)), value) for s, g in audit.KNOTS.items()}

    def response(positions):
        assert len(positions) > 0
        return constant(len(positions), 0.0)

    raw = constant(2, 0.0)
    # Separate times and separate windows can peak at different energies.
    raw["AP9"][0, :5] = 4
    raw["AP9"][1, 5:] = 1
    original = audit.window(orbit, 2, (19,), raw, response)
    s = original["AP9"]
    # First row: 4 over 0.2..0.8, then a linear drop to 0 at 1 MeV.
    # Second row: a ramp from 0.8 to 1 MeV, then 1 to 300 MeV.
    assert s["band_mean"] == pytest.approx((2.8 + 299.1) / 2)
    assert s["band_envelope"] > s["max_simultaneous_band"]
    assert original["AE9"]["band_mean"] == 0.0

    a, b = [
        audit.window(
            orbit,
            2,
            (19,),
            {k: np.repeat(y[i : i + 1], 2, axis=0) for k, y in raw.items()},
            response,
        )["AP9"]
        for i in (0, 1)
    ]
    comp = audit.compare(s, a, b, "AP9")
    for key in ("band_mean", "band_envelope", "max_simultaneous_band"):
        assert comp[key]["pooled"] == pytest.approx(s[key])
        assert comp[key]["first_vs_pooled_pct"] == pytest.approx(0.0)
    assert audit.change(0.0, 0.0) is None
    assert audit.change(1.0, 0.0) is None
    assert audit.change(0.0, 1.0) == 100.0


def test_missing_invalid_or_negative_flux_is_not_a_valid_window():
    for value in (np.nan, np.inf, -1.0):
        with pytest.raises(ValueError, match="timeline"):
            audit.interpolate({"AP9": np.full((2, len(audit.KNOTS["AP9"])), value)}, 2)
    with pytest.raises(ValueError, match="timeline"):
        audit.interpolate({"AP9": np.ones((1, len(audit.KNOTS["AP9"])))}, 2)


def test_behind_al_uses_full_grid_and_applies_lifetime_once(monkeypatch):
    seen = []

    def transfer(*, spectrum, tables, thickness_g_cm2):
        assert thickness_g_cm2 == 3.0
        assert spectrum.x in audit.GRIDS.values()
        seen.append((spectrum.y_unit, spectrum.y[-1]))
        # Unequal exit bin widths, deliberately unrelated to the incident energies.
        out = SimpleNamespace(bin_edges=(0.0, 0.1, 0.8), y=(2.0, 4.0))
        return SimpleNamespace(total=out, primary=out)

    monkeypatch.setattr(audit, "calculate_erb_proton_shielding_spectrum", transfer)
    monkeypatch.setattr(audit, "calculate_erb_electron_shielding_spectrum", transfer)
    monkeypatch.setattr(audit, "load_normative_shielding_tables", lambda: None)
    case = {
        group: {
            s: {key: np.full(len(g), value) for key in ("mean", "envelope")}
            for s, g in audit.GRIDS.items()
        }
        for group, value in (("initial", 2.0), ("A", 3.0), ("B", 5.0))
    }
    results = audit.shield_check(case, 3.0)
    assert (
        seen
        == [
            (Unit.DIFFERENTIAL_FLUENCE, 2 * audit.MISSION_SECONDS),
            (Unit.DIFFERENTIAL_FLUENCE, 4 * audit.MISSION_SECONDS),
            (Unit.DIFFERENTIAL_FLUX, 2.0),
            (Unit.DIFFERENTIAL_FLUX, 5.0),
        ]
        * 2
    )
    for s in audit.GRIDS:
        for row in results[s].values():
            assert row["pooled"] == pytest.approx(3.0)
