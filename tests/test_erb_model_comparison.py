"""Paired IRENE comparison without requiring IRENE, SpacePy or external data."""

from dataclasses import replace

import numpy as np
import pytest

from radar.erb.field import ErbFieldLineSample
from radar.erb.irbem import GSFC70, JC60, Track
from radar.erb.irene_io import read_irene_samples
from radar.erb.model import OstErbModel
from scripts import check_erb_models as audit


def _write_exports(folder, xyz, thresholds, *, differential=False):
    tag = "AP9_out_mean_flux.txt"
    header = [
        f"# Irene Model output file: ./{tag}", "# Irene Software Version: 1.58.001", "#",
        "# Model type: AP9", "# Particle species: H+", "# Flux type: Integral",
        "# Flux direction: Omnidirectional",
        "# Energy levels (MeV): " + " ".join(map(str, thresholds)), "#",
        "# Time format: Modified Julian Date",
        "# Coordinate system: GEO (Geographic) Cartesian in km", "# Data Delimiter: comma", "#",
        "# datetime(mjd),posx(km),posy(km),posz(km),flux(#/cm^2/s)",
    ]
    integrals = np.tile(np.arange(len(thresholds), 0, -1), (len(xyz), 1))
    if differential:
        header[5] = "# Flux type: 1PtDiff"
        header[-1] = header[-1].replace("#/cm^2/s", "#/cm^2/s/MeV")
        integrals = integrals[:, ::-1]
    integrals[-1] = 0
    np.savetxt(folder / tag, np.column_stack((xyz, integrals)), delimiter=",",
               comments="", header="\n".join(header))
    tag = "AP9_out_adiabat.txt"
    aux = np.ones((len(xyz), 13))
    aux[:, 0], aux[-1, 7] = 90., -1.e31
    title = ("# datetime(mjd),posx(km),posy(km),posz(km),pitchAngle(deg),BLocal(nT),"
             "BEquat(nT),MLT(hr),BlocX(nT),BlocY(nT),BlocZ(nT),Lm,K,Phi,L*,Hmin(km),AlphaEq(deg)")
    head = [f"# Irene Model output file: ./{tag}", header[1], *(["#"] * 5), *header[9:13], title]
    np.savetxt(folder / tag, np.column_stack((xyz, aux)), delimiter=",",
               comments="", header="\n".join(head))


@pytest.mark.parametrize(("old", "new"), [
    ("1.58.001", "1.58.000"), ("Omnidirectional", "Directional"),
    ("Integral", "1PtDiff"), ("#/cm^2/s", "#/cm^2/s/MeV"), ("GEO", "GEI"),
    ("_mean_flux", "_pctile_flux"), ("0.2 0.6", "0.2 0.7"),
])
def test_bad_export_rejected(tmp_path, old, new):
    xyz = audit.trajectory("LEO", 4)[1]
    edges = (.2, .6)
    _write_exports(tmp_path, xyz, edges)
    file = tmp_path / "AP9_out_mean_flux.txt"
    content = file.read_text(encoding="ascii")
    assert old in content
    file.write_text(content.replace(old, new), encoding="ascii")
    with pytest.raises(ValueError):
        audit.read_irene(tmp_path, "AP9", xyz, edges)


def test_native_differential_can_increase_but_is_not_an_integral(tmp_path):
    xyz = audit.trajectory("LEO", 4)[1]
    edges = (.2, .6)
    _write_exports(tmp_path, xyz, edges, differential=True)
    flux, ok, meta = audit.read_irene(tmp_path, "AP9", xyz, edges, differential=True)
    assert tuple(flux[0]) == (1, 2)
    assert not ok[-1] and meta["nonzero_without_lm"] == 0
    with pytest.raises(ValueError):
        audit.read_irene(tmp_path, "AP9", xyz, edges)
    _write_exports(tmp_path, xyz, edges)
    with pytest.raises(ValueError):
        audit.read_irene(tmp_path, "AP9", xyz, edges, differential=True)


def test_diagnostic_pairs_and_historical_mask_are_not_flux_validity(tmp_path):
    xyz = audit.trajectory("LEO", 4)[1][:6]
    edges = (.2, .6)
    _write_exports(tmp_path, xyz, edges, differential=True)
    path = tmp_path / "AP9_out_adiabat.txt"
    header = "\n".join(path.read_text(encoding="ascii").splitlines()[:12])
    a = np.loadtxt(path, delimiter=",")
    a[0, 11] = -1.e31
    a[1, 11] = -1.5
    a[2, 12] = -1.e31  # K absent
    a[3, [13, 15]] = -1.e31  # neither Phi nor Hmin
    a[4, 13] = -1.e31  # Hmin alone with K is a reported pair
    a[4, 15] = -340.
    np.savetxt(path, a, delimiter=",", comments="", header=header)
    data = read_irene_samples(tmp_path, "AP9", xyz, edges, differential=True)
    assert data.diagnostics() == {
        "lm_positive_90": 3, "lm_fill_90": 2, "lm_other_90": 1,
        "nonzero_lm_fill_90": 1, "missing_pair_90": 2,
        "nonzero_missing_pair_90": 2, "zero_vectors": 1,
    }
    flux, old_mask, _ = audit.read_irene(tmp_path, "AP9", xyz, edges, differential=True)
    np.testing.assert_array_equal(flux, data.flux)
    assert old_mask.tolist() == [False, False, True, True, True, False]


@pytest.mark.parametrize("value", [-1.e31, np.nan, np.inf, -1.])
def test_bad_native_value_is_not_a_zero_or_diagnostic_fill(tmp_path, value):
    xyz = audit.trajectory("LEO", 4)[1][:3]
    edges = (.2, .6)
    _write_exports(tmp_path, xyz, edges, differential=True)
    path = tmp_path / "AP9_out_mean_flux.txt"
    header = "\n".join(path.read_text(encoding="ascii").splitlines()[:14])
    a = np.loadtxt(path, delimiter=",")
    a[-1, -1] = value
    np.savetxt(path, a, delimiter=",", comments="", header=header)
    with pytest.raises(ValueError):
        read_irene_samples(tmp_path, "AP9", xyz, edges, differential=True)


def test_same_positions_time_and_channels_required(tmp_path):
    xyz = audit.trajectory("HEO", 12)[1]
    assert xyz.shape == (120, 4)
    _write_exports(tmp_path, xyz, (.2, .6))
    flux, ok, _ = audit.read_irene(tmp_path, "AP9", xyz, (.2, .6))
    assert np.all(flux[-1] == 0) and not ok[-1] and np.all(ok[:-1])
    bad = xyz.copy()
    bad[:2, 1:] = xyz[1::-1, 1:]
    for wrong in (xyz[:-1], bad, xyz + [1 / 86400, 0, 0, 0]):
        with pytest.raises(ValueError):
            audit.read_irene(tmp_path, "AP9", wrong, (.2, .6))


def test_missing_solar_states_are_not_renormalized_or_relabelled():
    states = np.array([[4., 4.], [8., 8.]]), np.full((2, 2), np.nan)
    result = audit._ost_channels(states, np.array([True, False]), .25, (1., 3.))
    assert result == {"band": 3., "bins": [3.]}  # 4 × 0.75 × 2 MeV / 2 samples
    assert audit._ost_channels(states, np.zeros(2, bool), .25, (1., 3.)) is None
    assert audit._distance(result, audit._channels(np.zeros(2))) is None
    assert audit._distance(audit._channels(np.array([2., 2., 1.])),
                           audit._channels(np.array([2., 0., 0.]))) == 2.
    with pytest.raises(ValueError, match="rising"):
        audit._channels(np.array([1., 2.]))


def test_coverage_intersections_keep_the_full_time_denominator(tmp_path):
    xyz = audit.trajectory("LEO", 4)[1][:4]
    edges = OstErbModel()._tables().proton_min.energies_mev
    _write_exports(tmp_path, xyz, edges)
    good = ErbFieldLineSample(2., 1., 10., 10., True)
    fields = [good, replace(good, valid=False), good, good]
    low = Track(JC60, np.full(4, 2.), np.ones(4), 0)
    high = Track(GSFC70, np.array([2., 2., np.nan, 2.]), np.ones(4), 0)
    r = audit.compare(tmp_path, xyz, fields, (low, high), .4, True)
    assert (r["ost_both"], r["both8"], r["lm9"]) == (3, 3, 3)
    assert (r["common89_count"], r["common_count"]) == (2, 1)
    for mode, count in (("available", 3), ("common89", 2), ("common", 1)):
        assert r[mode]["model9"]["bins"] == [count / 4] * 9
    assert r["common89"]["ost"] is None
    assert r["common"]["model8"]["band"] > 0
    assert r["common89"]["model8"]["band"] == pytest.approx(2 * r["common"]["model8"]["band"])
    assert r["fraction9_outside_ost_pair"] == pytest.approx(1/3)
    assert r["fraction9_outside_ost_pair_to_last_edge"] == pytest.approx([1/3] * 9)
