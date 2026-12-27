"""Step 4.4: keep fixed products, time quadrature and initial phase distinct."""

import json
import math

import pytest

from radar.geomagnetic.rigidity import RigidityGrid
from radar.geomagnetic.ost_mission import MISSION_MLT_NODES, MISSION_STEPS_PER_ORBIT
from scripts import check_geomagnetic_mission as diagnostic


GRID = RigidityGrid((0.2, 0.3, 0.5))


def _fixed():
    def row(y, unit):
        return dict(x=(1., 3., 9.), access=diagnostic.SourceAccess(y, (0, 1, 2)), unit=unit)

    sources = {
        "sep:p:peak_flux": row((1., 2., 1.), "cm^-2 s^-1 MeV^-1"),
        "sep:p:mission_fluence": row((3., 6., 3.), "cm^-2 MeV^-1"),
        "gcr:Po:mission_fluence": row((0., 0., 0.), "cm^-2 MeV^-1"),
    }
    return GRID, sources, {}


def test_matrix_separates_one_variable_at_a_time_and_keeps_all_modes(monkeypatch):
    seen = []
    calls = []

    def sources():
        calls.append(True)
        return _fixed()

    def access(orbit, grid, **opts):
        assert grid is GRID
        assert opts["kp"] == 3 and opts["apply_disturbance"]
        assert opts["mlt_sample_count"] == MISSION_MLT_NODES and opts["shadow"] == "geometric"
        seen.append((orbit, opts["duration_s"], opts["raan_deg"], opts["steps_per_orbit"]))
        return ((.4 if opts["steps_per_orbit"] == 60 else .5),) * len(grid.values_gv)

    monkeypatch.setattr(diagnostic, "_sources", sources)
    report = diagnostic.build_report(("HEO", "LEO", "GEO"), 60, access=access)
    assert len(calls) == 1
    assert len(seen) == len(set(seen)) == 24
    assert report["status"] == "INCOMPLETE" and not report["normative_export_allowed"]
    assert report["mission"]["launch_year"] == 2026
    assert report["mission"]["lifetime_years"] == 5
    assert report["mission"]["sep_exceedance_probability"] == .1
    assert json.dumps(report, allow_nan=False)
    for orbit in report["orbits"].values():
        assert "factors" not in orbit
        changes = orbit["comparisons"]
        assert len(changes) == 12
        for pair in changes:
            a, b = pair["base"], pair["refined"]
            for axis, field, bounds in (
                ("density", "steps_per_orbit", (60, 120)),
                ("phase", "raan_deg", (0., 90.)),
                ("window", "duration_s", (1382400., 157788000.)),
            ):
                if axis == pair["axis"]:
                    assert (a[field], b[field]) == bounds
                else:
                    assert a[field] == b[field]
            for run in (a, b):
                assert 0 < run["last_cell_s"] <= run["step_s"]
                assert run["weight_sum_s"] == pytest.approx(run["duration_s"], abs=1e-6, rel=0)
            assert pair["unscored_integrals"] == 1 and pair["joint_zero_nodes"] == 3
            assert pair["nonzero_pairs"] == 6 and pair["zero_transitions"] == 0
            assert pair["rows"]["gcr:Po:mission_fluence"]["integral_status"] == "UNSCORED"
            peak, fluence = (pair["rows"][f"sep:p:{k}"] for k in ("peak_flux", "mission_fluence"))
            for kind, run in (("base", a), ("refined", b)):
                assert peak[kind] == pytest.approx(12 * (.4 if run["steps_per_orbit"] == 60 else .5))
                assert fluence[kind] == pytest.approx(3 * peak[kind])
            if pair["axis"] == "density":
                assert pair["failed_integrals"] == 2 and pair["failed_nodes"] == 6
                assert peak["signed_percent"] == pytest.approx(-20)
                assert pair["worst_integral"]["percent"] == pytest.approx(20)
                assert pair["worst_channel"]["percent"] == pytest.approx(20)
            else:
                assert pair["failed_integrals"] == pair["failed_nodes"] == 0
            if pair["axis"] == "density" and a["window"] == "mission":
                assert sum(r["signed_percent_of_refined_integral"]
                           for r in peak["failed_channels"]) == pytest.approx(-20)
                assert [r["weight_mev"] for r in peak["failed_channels"]] == [1, 4, 3]
            else:
                assert "failed_channels" not in peak


def test_factors_change_one_setting_and_use_the_correct_signed_reference(monkeypatch):
    seen = []

    def access(orbit, grid, **opts):
        seen.append(opts)
        if opts["mlt_sample_count"] == 2 * MISSION_MLT_NODES:
            return (.25,) * 3
        if not opts["apply_disturbance"]:
            return (0.,) * 3
        if opts["kp"] != 3:
            return ({0: .125, 9: .75}[opts["kp"]],) * 3
        return ({"geometric": .5, "printed": .25, "none": 1.}[opts["shadow"]],) * 3

    monkeypatch.setattr(diagnostic, "_sources", _fixed)
    report = diagnostic.build_report(("HEO",), access=access, factors=True)
    assert report["base_steps"] == MISSION_STEPS_PER_ORBIT
    orbit = report["orbits"]["HEO"]
    assert len(orbit["comparisons"]) == 12 and len(orbit["factors"]) == 6 and len(seen) == 14
    factors = {pair["axis"]: pair for pair in orbit["factors"]}
    mlt = factors.pop("mlt_density")
    default = mlt["base"]
    assert mlt["kind"] == "convergence"
    assert default["steps_per_orbit"] == MISSION_STEPS_PER_ORBIT and default["raan_deg"] == 0.
    assert default["window"] == "mission" and default["duration_s"] == 157788000.
    assert default["mlt_sample_count"] == MISSION_MLT_NODES
    assert mlt["refined"]["mlt_sample_count"] == 2 * MISSION_MLT_NODES
    assert mlt["failed_integrals"] == 2 and mlt["failed_nodes"] == 6
    peak = mlt["rows"]["sep:p:peak_flux"]
    assert peak["signed_percent"] == 100
    assert len(peak["failed_channels"]) == 3
    assert sum(c["signed_percent_of_refined_integral"] for c in peak["failed_channels"]) == pytest.approx(100)
    expected = {
        "kp0": ("kp", 0, -75), "kp9": ("kp", 9, 50),
        "quiet": ("apply_disturbance", False, -100),
        "printed": ("shadow", "printed", -50), "none": ("shadow", "none", 100),
    }
    assert factors.keys() == expected.keys()
    for axis, pair in factors.items():
        field, value, percent = expected[axis]
        assert pair["kind"] == "sensitivity"
        assert pair["refined"] == default
        assert pair["base"] == {**default, field: value, "psi_sha256": pair["base"]["psi_sha256"]}
        assert pair["rows"].keys() == _fixed()[1].keys()
        assert pair["joint_zero_nodes"] == 3 and pair["unscored_integrals"] == 1
        assert pair["zero_transitions"] == (6 if axis == "quiet" else 0)
        assert "failed_integrals" not in pair and "failed_nodes" not in pair
        for key, row in pair["rows"].items():
            assert row["signed_percent"] == (None if key.startswith("gcr:") else percent)
            assert "integral_status" not in row and "failed_nodes" not in row


def test_exact_threshold_zero_transitions_and_zero_reference_are_not_passes():
    def point(v):
        return {"source": dict(x=(1., 2.), y=(v, v), integral=v, unit="unit")}

    for left, right, percent in ((99., 100., -1.), (101., 100., 1.),
                                 (0., 100., -100.), (100., 0., None)):
        pair = diagnostic._comparison("density", point(left), point(right), details=True)
        row = pair["rows"]["source"]
        assert row["signed_percent"] == percent
        assert row["integral_status"] == "FAILED"
        assert pair["failed_integrals"] == 1 and pair["failed_nodes"] == 2
        assert pair["zero_transitions"] == (2 if not left or not right else 0)
        assert row["failed_channels"][0]["absolute_delta"] == abs(left-right)
    pair = diagnostic._comparison("density", point(0.), point(0.), details=True)
    assert pair["unscored_integrals"] == 1 and pair["joint_zero_nodes"] == 2
    assert pair["worst_integral"] is pair["worst_channel"] is None


@pytest.mark.parametrize("access", [
    (), (.1, .2), (.1, .2, .3, .4), (.5, .2, .6), (-.1, .2, .3), (0., .1, 1.1),
    (0., float("nan"), .7),
])
def test_missing_invalid_or_unsorted_access_aborts(access):
    with pytest.raises(ValueError):
        diagnostic._weighted(_fixed()[1], GRID, access)


@pytest.mark.parametrize(("names", "steps"), [
    ((), 120), (("HEO", "HEO"), 120), (("BOGUS",), 120),
    (("HEO",), True), (("HEO",), 0), (("HEO",), 3), (("HEO",), 1.5),
])
def test_invalid_cases_abort_before_computation(names, steps, monkeypatch):
    monkeypatch.setattr(diagnostic, "_sources", lambda: pytest.fail("unexpected calculation"))
    with pytest.raises(ValueError):
        diagnostic.build_report(names, steps)


def test_complete_real_reference_inventory_and_identity_at_unit_access():
    grid, sources, inventory = diagnostic._sources()
    assert len(inventory) == len(sources) == 234
    assert {key for key, r in inventory.items() if r["zero"]} == {
        f"gcr:{symbol}:{kind}" for symbol in ("Po", "At", "Rn", "Fr", "Ra", "Ac", "Pa")
        for kind in ("maximum_flux", "mission_fluence")
    }
    assert any(r["status"] == "incomplete" and r["reasons"] for r in inventory.values())
    assert {index for row in sources.values() for index in (
        *row["access"].indices, *row["access"].akl_indices,
    )} == set(range(len(grid.values_gv)))
    mixed = {key for key, row in sources.items() if row["access"].akl_indices}
    assert mixed == {
        f"gcr:{symbol}:{kind}" for symbol in ("He", "C", "N", "O", "Ne", "Ar")
        for kind in ("maximum_flux", "mission_fluence")
    }
    output = diagnostic._weighted(sources, grid, (1.,) * len(grid.values_gv))
    for key, r in inventory.items():
        assert r["mission_duration_s"] == (157788000. if r["mode"] == "cumulative" else None)
        assert output[key]["integral"] == r["integral"]
        assert output[key]["y"] == sources[key]["access"].y

    # Access only above 1 GV separates singly charged oxygen from bare nuclei.
    # Evaluate V.13 directly at all 60 monthly midpoints for this isolated term.
    cut = diagnostic._weighted(sources, grid, tuple(float(r > 1.) for r in grid.values_gv))
    for kind in ("maximum_flux", "mission_fluence"):
        key = f"gcr:O:{kind}"
        plan = sources[key]["access"]
        assert inventory[key]["akl_mass_to_charge_used"] == 16.
        index = next(i for i, (main, akl) in enumerate(zip(
            plan.indices, plan.akl_indices, strict=True,
        )) if grid.values_gv[main] < 1. < grid.values_gv[akl])
        energy = sources[key]["x"][index]
        rates = []
        for month in range(60):
            t = (59.5 - month) / 12  # 2026–2030: time remaining to cycle boundary.
            gamma = .15 - 4.5e-5 * t**4.6
            rates.append(4 * math.pi * 2.4e-4 * math.exp(-.08 * t**2.5 - gamma * energy))
        expected = max(rates) if kind == "maximum_flux" else sum(rates) * 365.25 * 86400 / 12
        assert cut[key]["y"][index] == pytest.approx(expected, rel=1e-12)
        assert 0. < cut[key]["y"][index] < plan.y[index]
