"""Controls for the offline COSRAD comparison; no private capture is required."""

from hashlib import sha256
from pathlib import Path

import pytest

from radar.core.project import OrbitConfig
from radar.geomagnetic.rigidity import RigidityGrid
from radar.physics.ost_rigidity import proton_kinetic_energy_to_rigidity_gv
from radar.shielding.mission_grids import mission_grids
from scripts import check_cosrad_incident46 as incident
from scripts.compare_cosrad_cutoff import CutoffTable


def test_log_hypothesis_preserves_printed_and_base_nodes_without_extending_support() -> None:
    labels = tuple(float(f"{10 ** (i / 10):.2e}") for i in range(42))
    base = mission_grids(2).sep_proton
    axis, nominal = incident._grid(base, labels)
    assert set(base) | set(nominal) | set(labels[:-1]) == set(axis)
    assert axis[-1] == base[-1] < labels[-1] == 12600
    assert nominal[20] == labels[20] == 100
    with pytest.raises(ValueError, match="energy labels"):
        incident._grid(base, (1.0, 1.27))


def test_access_separates_closed_transition_plateau_and_unobserved_tail() -> None:
    table = CutoffTable(
        orbit=OrbitConfig.circular(altitude_km=1600, inclination_deg=0),
        rigidity_grid=RigidityGrid((0.1, 7.94, 10.0, 12.6, 25.1)),
        values=(0.0, 0.0, 0.533, 0.799, 0.799),
        raw_header=(),
        source_sha256="",
    )
    assert incident._zone(table, proton_kinetic_energy_to_rigidity_gv(100.0)) == ("blocked", 0.0)
    assert incident._zone(table, 7.94) == ("blocked", 0.0)
    assert incident._zone(table, 10.0) == ("transition", 0.533)
    zone, factor = incident._zone(table, 11.3)
    assert zone == "transition" and factor == pytest.approx((0.533 + 0.799) / 2)
    assert incident._zone(table, 25.1) == ("plateau", 0.799)
    assert incident._zone(table, 25.2) == ("outside", None)
    assert incident._zone(table, 0.09) == ("outside", None)


def test_peak_ratio_requires_intersection_across_every_channel() -> None:
    axis = (1.0, 10.0)
    ref = (axis, (1.24, 0.01))
    paired = incident._peak_ratio((axis, (0.996, 0.00803)), ref, 0.803)
    assert paired["consistent_with_plateaus"]
    assert paired["lower"] <= 0.803 <= paired["upper"]
    conflict = incident._peak_ratio((axis, (0.996, 0.009)), ref, 0.803)
    assert not conflict["common_multiplier_possible"]
    assert not conflict["consistent_with_plateaus"]
    with pytest.raises(ValueError, match="paired"):
        incident._peak_ratio((axis, (0.996, 0.0)), ref, 0.803)
    with pytest.raises(ValueError, match="paired"):
        incident._peak_ratio(((1.0, 11.0), (0.996, 0.00803)), ref, 0.803)


def test_statistics_keep_zero_mismatches_out_of_ratios() -> None:
    rows = [
        dict(
            zone="blocked",
            radar=r,
            cosrad=c,
            outside_magnetosphere=10.0,
            plateau_only=8.0,
            linear_cutoff=0.0,
            printed_energy_radar=None,
            printed_energy_outside=None,
        )
        for r, c in ((0, 0), (0, 1), (2, 0), (2, 3))
    ]
    report = incident._summary(rows)["all"]
    assert report["n"] == 4 and report["cosrad_zeros"] == report["radar_zeros"] == 2
    assert report["cosrad_only"] == report["radar_only"] == 1
    ratios = report["cosrad_over_positive"]
    assert ratios["radar"]["n"] == 1 and ratios["radar"]["median"] == 1.5
    assert ratios["linear_cutoff"] is None and ratios["printed_energy_radar"] is None


def test_wrong_orbit_capture_and_wrong_shape_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(incident.ARCHIVES, 1600, tmp_path)
    data = b"not a COSRAD spectrum"
    (tmp_path / "sfxm.txt").write_bytes(data)
    with pytest.raises(ValueError, match="Different capture"):
        incident._hydrogen(1600, "sfxm")
    monkeypatch.setitem(incident.PINS, (1600, "sfxm"), sha256(data).hexdigest())
    with pytest.raises(ValueError, match="SEP header"):
        incident._hydrogen(1600, "sfxm")
