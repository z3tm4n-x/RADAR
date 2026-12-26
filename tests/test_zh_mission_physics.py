"""Small independent checks on the Appendix Zh time and rigidity operator."""

import math

import pytest

from radar.core.project import OrbitConfig
from radar.core.types import OrbitType
from radar.geomagnetic.ost import ost_cutoff_rigidity_gv
from radar.geomagnetic.ost_disturbance import ost_disturbed_cutoff_rigidity_gv
from radar.geomagnetic.ost_mission import mission_access
from radar.geomagnetic.ost_orbit import sample_ost_orbit_times
from radar.geomagnetic.rigidity import RigidityGrid


_HEO = OrbitConfig(OrbitType.ELLIPTIC, 500.0, 39700.0, 63.4)
_GEO = OrbitConfig.circular(35786.0, 0.0)


def _period(orbit: OrbitConfig) -> float:
    a = 6371.2 + (orbit.perigee_altitude_km + orbit.apogee_altitude_km) / 2
    return 2 * math.pi / math.sqrt(398600.4418 / a**3)


def _visible(height: float, policy: str) -> float:
    if policy == "none":
        return 1.0
    eta = 6371.2 / (6371.2 + height)
    if policy == "printed":
        # cos(arctan(x)) written without a singular division at the surface.
        return 0.5 + 0.5 * (1 - eta) ** 2 / math.hypot((1 - eta) ** 2, eta)
    # Solid angle of a disk of angular radius asin(eta) divided by 4 pi.
    return 1 - math.sin(math.asin(eta) / 2) ** 2


def test_strict_vertical_cutoff_at_table_node_and_across_greenwich():
    orbit = OrbitConfig.circular(450.0, 0.0)
    # First instant: equator, reference altitude. The 0° and 330° entries
    # are 11.908 and 11.536 GV. Longitude 345° is between the two.
    cutoff = 11.908
    grid = RigidityGrid((math.nextafter(cutoff, 0.0), cutoff, math.nextafter(cutoff, math.inf)))
    assert mission_access(
        orbit,
        grid,
        duration_s=1.0,
        steps_per_orbit=60,
        apply_disturbance=False,
        shadow="none",
    ) == (0.0, 0.0, 1.0)
    for node in (-15.0, 345.0):
        assert mission_access(
            orbit,
            RigidityGrid((11.721, 11.723)),
            duration_s=1.0,
            steps_per_orbit=60,
            raan_deg=node,
            apply_disturbance=False,
            shadow="none",
        ) == (0.0, 1.0)


def test_height_scaling_uses_geocentric_radius_not_altitude():
    # Double the reference radius: 11.908 / 4 = 2.977 GV.
    orbit = OrbitConfig.circular(7271.2, 0.0)
    grid = RigidityGrid((2.976, 2.978))
    assert mission_access(
        orbit,
        grid,
        duration_s=1.0,
        steps_per_orbit=60,
        apply_disturbance=False,
        shadow="none",
    ) == (0.0, 1.0)


def test_polar_rows_are_clamped_and_zero_cutoff_does_not_acquire_a_floor():
    # At t=0 the northern orbit is at (89°, 240°) and the southern one at
    # (-89°, 0°). Tabulated Rc on the corresponding ±85° rows is 0 and
    # 0.106 GV. The 1e-4 GV floor belongs only in the disturbance exponent.
    north = OrbitConfig(OrbitType.CIRCULAR, 450.0, 450.0, 89.0, 90.0)
    south = OrbitConfig(OrbitType.CIRCULAR, 450.0, 450.0, 89.0, 270.0)
    assert mission_access(
        north,
        RigidityGrid((1e-9, 1e-6)),
        duration_s=1.0,
        steps_per_orbit=60,
        raan_deg=150.0,
        shadow="none",
    ) == (1.0, 1.0)
    assert mission_access(
        south,
        RigidityGrid((0.105, 0.107)),
        duration_s=1.0,
        steps_per_orbit=60,
        raan_deg=90.0,
        shadow="none",
        apply_disturbance=False,
    ) == (0.0, 1.0)


@pytest.mark.parametrize(
    "height, geometric, printed",
    [
        (0.0, 0.5, 0.5),
        (400.0, 0.6693057464670066, 0.501854385915588),
        (35786.0, 0.994256980109276, 0.989353015577026),
    ],
)
def test_high_rigidity_plateau_is_visible_sky_not_duration(height, geometric, printed):
    orbit = OrbitConfig.circular(height, 0.0)
    grid = RigidityGrid((20.0, 100.0))
    for policy, fraction in (("geometric", geometric), ("printed", printed), ("none", 1.0)):
        values = mission_access(
            orbit,
            grid,
            duration_s=1.25 * _period(orbit),
            steps_per_orbit=12,
            shadow=policy,
        )
        assert values == pytest.approx((fraction, fraction), rel=2e-14)


@pytest.mark.parametrize(
    "kp, nodes, passing",
    [
        (0, 24, (0, 12, 23)),
        (3, 24, (7, 15, 23)),
        (9, 24, (15, 19, 23)),
        (3, 48, (13, 30, 46)),
    ],
)
def test_pointwise_hours_not_mean_disturbance_or_kp_zero_as_quiet(kp, nodes, passing):
    # Rc = 11.908 (6821.2/42157.2)^2 GV. Count strict passes for
    # t = 24 i/N in Zh.4–6 at this one position, without averaging delta.
    grid = RigidityGrid((0.05, 0.1, 0.25))
    values = mission_access(
        _GEO,
        grid,
        duration_s=1.0,
        steps_per_orbit=24,
        kp=kp,
        mlt_sample_count=nodes,
        shadow="none",
    )
    assert values == pytest.approx(tuple(v / nodes for v in passing), abs=2e-15, rel=0.0)
    assert mission_access(
        _GEO,
        grid,
        duration_s=1.0,
        steps_per_orbit=24,
        kp=kp,
        apply_disturbance=False,
        shadow="none",
    ) == (0.0, 0.0, 0.0)


def test_final_quarter_cell_contributes_one_fifth_not_half_or_zero():
    # At t=0 cutoff is >5 GV, at T/4 it is <5 GV. The second sample
    # covers only dt/4, so its contribution is (dt/4)/(dt+dt/4).
    step = _period(_HEO) / 4
    grid = RigidityGrid((5.0, 100.0))
    for length, expected in ((1.0, 0.0), (1.25, 0.2), (2.0, 0.5)):
        values = mission_access(
            _HEO,
            grid,
            duration_s=length * step,
            steps_per_orbit=4,
            apply_disturbance=False,
            shadow="none",
        )
        assert values == pytest.approx((expected, 1.0), rel=0.0, abs=2e-15)


@pytest.mark.parametrize(
    "orbit, node",
    [
        (_HEO, 90.0),
        (OrbitConfig.circular(400.0, 51.6), 359.9),
        (OrbitConfig.circular(450.0, 89.0), 30.0),
    ],
)
@pytest.mark.parametrize("policy", ["geometric", "printed", "none"])
def test_mission_against_explicit_scalar_sum_over_left_cells_and_hours(
    orbit,
    node,
    policy,
    monkeypatch,
):
    # Include two revolutions, both sides of the equator and a fractional last cell.
    # Near-polar case also crosses the limits of the tabulated latitude range.
    step = _period(orbit) / 32
    times = tuple(i * step for i in range(67))
    points = sample_ost_orbit_times(orbit, times, raan_deg=node)
    weights = (1.0,) * 66 + (0.375,)
    grid = RigidityGrid((0.01, 0.05, 0.1, 0.25, 0.75, 1.0, 2.0, 4.0, 7.0, 13.0, 20.0))
    terms = []
    for p, w in zip(points, weights, strict=True):
        rc = ost_cutoff_rigidity_gv(
            latitude_deg=p.latitude_deg,
            longitude_deg=p.longitude_deg,
            altitude_km=p.altitude_km,
        )
        for hour in range(0, 24, 2):
            threshold = ost_disturbed_cutoff_rigidity_gv(
                cutoff_rigidity_gv=rc,
                kp=3,
                magnetic_local_time_hours=hour,
            )
            terms.append((threshold, w * _visible(p.altitude_km, policy)))
    expected = tuple(
        math.fsum(weight for rc, weight in terms if r > rc) / (12 * sum(weights))
        for r in grid.values_gv
    )
    # A non-commensurate block length exercises phase continuation across
    # boundaries and leaves only the fractionally weighted point in block 7.
    monkeypatch.setattr("radar.geomagnetic.ost_mission._BLOCK", 11)
    actual = mission_access(
        orbit,
        grid,
        duration_s=sum(weights) * step,
        steps_per_orbit=32,
        raan_deg=node,
        mlt_sample_count=12,
        shadow=policy,
    )
    assert actual == pytest.approx(expected, rel=0.0, abs=2e-13)
    assert all(0 <= x <= y <= 1 for x, y in zip(actual, actual[1:]))
