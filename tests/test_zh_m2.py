"""Independent Appendix Zh controls; all times below are model seconds."""

import math

import numpy as np
import pytest

from radar.core.project import OrbitConfig
from radar.core.types import OrbitType
from radar.geomagnetic.ost import ost_cutoff_rigidity_gv
from radar.geomagnetic.ost_disturbance import ost_disturbed_cutoff_rigidity_gv
from radar.geomagnetic import ost_mission
from radar.geomagnetic.ost_mission import joint_access, mission_access, mission_grid, monthly_access
from radar.geomagnetic.rigidity import RigidityGrid
from scripts import check_zh_m2 as m2


@pytest.mark.parametrize("kp", [0, 3, 9])
@pytest.mark.parametrize("orbit", [
    OrbitConfig.circular(400., 51.6),
    OrbitConfig.circular(35786., 0.),
    OrbitConfig(OrbitType.ELLIPTIC, 500., 39700., 63.4, 270.),
])
@pytest.mark.parametrize("months", [3, 19])
def test_joint_access_reuses_cells_without_changing_either_reduction(
    orbit: OrbitConfig, kp: int, months: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sub-month and multi-month blocks. Split a cell between two months
    # and end the mission in the middle of a different cell.
    monkeypatch.setattr(ost_mission, "_BLOCK", 17)
    step, _, _ = mission_grid(orbit, 1., 120)
    duration = 146.375 * step
    sep = RigidityGrid((0.07, 0.1, 0.2, 0.5, 1., 2., 7., 13., 20.))
    gcr = RigidityGrid((0.04, 0.18, 0.5, 0.8, 3., 9., 18.))
    fixed = mission_access(orbit, sep, duration_s=duration, kp=kp, steps_per_orbit=120)
    history = monthly_access(orbit, gcr, duration_s=duration, months=months, kp=kp)
    original = ost_mission._cutoff
    sampled = 0

    def counted(lat: ost_mission.Array, lon: ost_mission.Array, r: ost_mission.Array) -> ost_mission.Array:
        nonlocal sampled
        sampled += len(lat)
        return original(lat, lon, r)

    monkeypatch.setattr(ost_mission, "_cutoff", counted)
    actual, monthly = joint_access(orbit, sep, gcr, duration_s=duration, months=months, kp=kp)
    assert sampled == 147
    assert actual == fixed
    assert monthly.tobytes() == history.tobytes()
    assert not monthly.flags.writeable


def test_table_and_all_interpolation_cells_including_the_seam() -> None:
    table = m2.reference_table()
    for latitude in np.arange(-85, 85, 5) + 1.25:
        for longitude in np.arange(0, 360, 30) + 22.5:
            actual = ost_cutoff_rigidity_gv(
                latitude_deg=float(latitude),
                longitude_deg=float(longitude),
                altitude_km=450.0,
            )
            assert actual == pytest.approx(float(table((latitude, longitude))), abs=2e-14)


@pytest.mark.parametrize("kp", range(10))
def test_all_zh6_coefficients_cutoff_and_saturation(kp: int) -> None:
    hours = np.arange(96) / 4.0
    quiet = np.r_[0.0, 1e-12, 1e-4, 0.005, 0.04, 0.1, 0.3, 1.0, 2.0, 4.0, 8.0, 15.217, 20.0]
    expected = m2.threshold(quiet, hours[:, None], kp)
    actual = [
        [
            ost_disturbed_cutoff_rigidity_gv(
                cutoff_rigidity_gv=float(r),
                magnetic_local_time_hours=float(h),
                kp=kp,
            )
            for r in quiet
        ]
        for h in hours
    ]
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
    assert np.all(np.diff(expected, axis=1) > 0)


def test_open_time_requires_strict_pass_and_weights_the_partial_cell() -> None:
    nodes = np.array([1.0, 2.0, 4.0])
    idx, before = m2.cells(4.0, 0.0, 6.0)
    idx2, after = m2.cells(4.0, 6.0, 11.0)
    assert idx.tolist() == [0, 1] and idx2.tolist() == [1, 2]
    assert before.tolist() == [4.0, 2.0] and after.tolist() == [2.0, 3.0]
    cuts = np.array([1.0, 0.0, 4.0])
    np.testing.assert_equal(m2.visible(nodes, cuts[idx], before), [2.0, 6.0, 6.0])
    np.testing.assert_equal(m2.visible(nodes, cuts[idx2], after), [2.0, 2.0, 2.0])


def test_sky_fraction_from_unit_sphere_solid_angle() -> None:
    # A ray from the satellite intersects Earth for z=cos(angle to nadir)
    # above the tangent. The unit sphere has area 2*pi*dz in this strip.
    for h in (0.0, 400.0, 450.0, 35786.0, 39700.0):
        eta = 6371.2 / (6371.2 + h)
        value = m2.shadow(np.array([6371.2 + h]), False)[0]
        assert value == pytest.approx(1 - (1 - math.sqrt(1 - eta**2)) / 2, abs=1e-15)
        phi = math.pi / 2 if not h else math.atan(eta / (1 - eta) ** 2)
        assert m2.shadow(np.array([6371.2 + h]), True)[0] == pytest.approx(
            0.5 * (1 + math.cos(phi)),
            abs=1e-15,
        )


@pytest.mark.parametrize(
    "orbit",
    [
        OrbitConfig.circular(400.0, 51.6),
        OrbitConfig.circular(35786.0, 0.0),
        OrbitConfig(OrbitType.ELLIPTIC, 500.0, 39700.0, 63.4, 270.0),
    ],
)
def test_cartesian_months_reproduce_fixed_access(
    orbit: OrbitConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(m2, "MONTH", 47001.7)
    monkeypatch.setattr(m2, "MONTHS", 3)
    grid = RigidityGrid((0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 5.0, 8.0, 20.0))
    access = m2.trajectory(orbit, np.asarray(grid.values_gv), 120, 24)
    for check, policy in (("printed", "printed"), ("uniform", "geometric")):
        expected = mission_access(
            orbit, grid, duration_s=3 * m2.MONTH, steps_per_orbit=120, shadow=policy
        )
        np.testing.assert_allclose(access[check].mean(axis=0), expected, atol=2e-13, rtol=0)


@pytest.mark.parametrize("kp", range(10))
@pytest.mark.parametrize("duration", [2.4, 47001.7])
def test_monthly_pass_uses_the_requested_kp_and_global_cell_clock(
    monkeypatch: pytest.MonkeyPatch, kp: int, duration: float,
) -> None:
    monkeypatch.setattr(m2, "MONTH", duration)
    monkeypatch.setattr(m2, "MONTHS", 4)
    orbit = OrbitConfig(OrbitType.ELLIPTIC, 500., 39700., 63.4, 270.)
    grid = RigidityGrid((.01, .1, .2, .5, 1., 2., 4., 8., 20.))
    expected = m2.trajectory(orbit, np.asarray(grid.values_gv), 120, 24, kp=kp)["uniform"]
    actual = monthly_access(orbit, grid, duration_s=4*duration, months=4, kp=kp)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)
    assert not actual.flags.writeable
    fixed = mission_access(orbit, grid, duration_s=4*duration, steps_per_orbit=120, kp=kp)
    combined, history = joint_access(orbit, grid, grid, duration_s=4*duration, months=4, kp=kp)
    assert combined == fixed
    np.testing.assert_array_equal(history, actual)
    np.testing.assert_allclose(actual.mean(axis=0), fixed, atol=2e-13, rtol=0)


def test_different_source_and_access_maxima_are_not_simultaneous() -> None:
    # First month: stronger source but no access. Second month: weak and open.
    main = np.array([[10.0], [1.0]])
    zero = np.zeros_like(main)
    access = np.array([[0.0], [1.0]])
    peak, fluence = m2.statistics(main, zero, access, access)
    fixed, fixed_fluence = m2.statistics(main, zero, access.mean(axis=0), access.mean(axis=0))
    assert (peak[0], fluence[0]) == (1.0, m2.MONTH)
    assert (fixed[0], fixed_fluence[0]) == (5.0, 5.5 * m2.MONTH)
    assert fixed[0] != main.max() * access.max()


def test_held_geo_repeats_one_longitude_not_an_orbit_with_secular_drift() -> None:
    grid = RigidityGrid((0.05, 0.1, 0.25, 100.0))
    expected = mission_access(
        OrbitConfig.circular(35786.0, 0.0), grid, duration_s=1.0, steps_per_orbit=120
    )
    held = m2.fixed_geo(np.array(grid.values_gv), 24)
    np.testing.assert_allclose(held, expected, rtol=2e-14)
    # Even time-varying sources have no covariance correction for fixed access.
    main = np.array([[10.0, 1.0, 5.0, 1.0], [1.0, 3.0, 0.0, 1.0]])
    peak, fluence = m2.statistics(main, main * 2, held, held[::-1])
    np.testing.assert_allclose(peak, main.max(axis=0) * (held + 2 * held[::-1]))
    np.testing.assert_allclose(fluence, main.sum(axis=0) * m2.MONTH * (held + 2 * held[::-1]))
