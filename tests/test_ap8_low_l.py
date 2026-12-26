"""Reproducible low-L experiment: no mutation of the project sources."""
import json

import numpy as np
import pytest

from radar.core.units import Unit
from radar.erb.irbem import GSFC70, JC60, Track
from scripts import check_ap8_low_l as check


def test_common_interval_projection_never_extends_below_the_ost_grid():
    e = (1., 2., 4.)
    y = np.array([[1., .5, .25], [0., 2., 4.]])
    edges = (1., 1.25, 3., 4.)
    linear = check._band_flux(e, y, edges)
    power = check._band_flux(e, y, edges, power=True)
    np.testing.assert_allclose(linear.sum(axis=1), [1.5, 7.])
    np.testing.assert_allclose(power[0], np.diff(np.log(edges)))  # k = -1
    np.testing.assert_allclose(power[1], linear[1])
    with pytest.raises(ValueError):
        check._band_flux(e, y, (.9, 2.))


def test_all_low_l_slices_and_unaltered_native_cutoffs():
    tables = check.load_ost_erb_appendix_a_tables()
    maps = check.load_ae8_ap8_radbelt_maps()
    for table, count, zero, inverted in (
        (tables.proton_min, 67, 113, 0), (tables.proton_max, 65, 103, 2),
    ):
        model = maps["AP8" + table.solar_state.upper()]
        rows = check._nodes(table, model)["rows"]
        assert len(rows) == count
        assert {r["L"] for r in rows} == {1.14, 1.16, 1.18, 1.2, 1.3, 1.4, 1.5}
        assert all(len(r["threshold_flags"]) == 10 and len(r["ap8"]) == 9 for r in rows)
        assert sum(v == 0 for r in rows for v in r["ap8"]) == zero
        assert sum(v < 0 for r in rows for v in r["ap8"]) == inverted
        assert all(("next_ap8" in r) == (r["L"] == 1.5) for r in rows)
        if table.solar_state == "min":
            seam = next(r for r in rows if r["L"] == 1.5 and r["B_over_B0"] == 1)
            assert sum(seam["ost_linear"][4:6]) == pytest.approx(196162.5)
            assert sum(seam["next_ap8"]["ap8"][4:6]) == pytest.approx(333617.31)
            assert seam["next_ap8"]["L"] == 3073 / 2048
    with pytest.raises(ValueError, match="state"):
        check._nodes(tables.proton_min, maps["AP8MAX"])


def test_masked_substitution_keeps_unknown_time_and_separate_peak(monkeypatch):
    def trace(samples):
        assert len(samples) == 4
        return tuple(Track(name, np.array([1.2, 1.2, 2., np.nan]),
                           np.array([1., 9., 1., np.nan]), 0) for name in (JC60, GSFC70))

    monkeypatch.setattr(check.lm, "engineering_grid", lambda orbit: (2, 2))
    monkeypatch.setattr(check, "historical_tracks", trace)
    report = check.run()
    assert not report["normative_export_allowed"] and report["status"] == "INCOMPLETE"
    orbit = json.loads(json.dumps(report, allow_nan=False))["orbit"]
    for c in orbit["coverage"].values():
        assert c["missing_coordinates"] == c["missing_ost_positions"] == c["ost_positions"] == 1
        assert c["inside_l_interval"] == c["low"] == 2
        assert c["ap8_5_30_mev"]["matched"]["positive"] == 1
    peak = orbit["spectra"]["proton maximum_flux"]
    fluence = orbit["spectra"]["proton mission_fluence"]
    assert peak["unit"] == Unit.DIFFERENTIAL_FLUX.value
    assert fluence["unit"] == Unit.DIFFERENTIAL_FLUENCE.value
    first = c["first_replaced_bin_zero_based"]
    assert peak["edges"][first-1] < .2 <= peak["edges"][first]
    for result in (peak, fluence):
        assert result["ap8"][:first] == result["substituted"][:first]
        assert result["ost_matched"][:first] == [0.] * first
    # One matched position out of four. MIN alone for the peak, mixed for the mean.
    ref = check.load_ost_erb_appendix_a_tables()
    matched = [check._band_flux(t.energies_mev, np.array([t.bounded_vector(
        l_shell=1.2, b_over_b0=1.)]), tuple(peak["edges"][first:])).sum()
        for t in (ref.proton_min, ref.proton_max)]
    w = orbit["max_fraction"]
    assert peak["integrals"]["ost_matched"] == pytest.approx(matched[0])
    expected = ((1-w)*matched[0] + w*matched[1])*orbit["seconds"]/4
    assert fluence["integrals"]["ost_matched"] == pytest.approx(expected)
    a = fluence["integrals"]
    assert a["substituted"] == pytest.approx(a["ap8"] - a["ap8_matched"] + a["ost_matched"])

    def outside(samples):
        return Track(JC60, np.full(len(samples), 2.), np.ones(len(samples)), 0)

    monkeypatch.setattr(check, "historical_peak_track", outside)
    refined = json.loads(json.dumps(check.run(refine=True), allow_nan=False))["orbit"]
    assert refined["peak_rounds"] == 9 and refined["peak_extra_samples"] > 0
    assert refined["coverage"] == orbit["coverage"]
    assert refined["spectra"]["proton mission_fluence"] == fluence
    # All extra probes repeat the third base point, outside the substitution mask.
    assert refined["spectra"]["proton maximum_flux"] == peak
