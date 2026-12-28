"""Batch subfloor audit: transfer tests do not require proprietary or retained inputs."""

import importlib
from dataclasses import asdict
import json
from math import nextafter
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return importlib.import_module("check_catima_all_subfloor_impact")


def test_closed_form_threshold_transfer_and_units(tool: ModuleType) -> None:
    # R*(E_in) = E_in-1; uniform Al stopping. Assume L_Si(E_exit)=2 E_exit
    # for E_exit <=1. For 0<=t<=2, path from E_exit=t/2 to 1 is 1-t/2.
    # Shield d=5: E_exit>=0 but <1 means E_in in [5,6), L>=1.5 means [5.75,6).
    def integral(a: float, b: float) -> float:
        return (b-a)*(b+a)/2  # strictly positive incident density rho(E)=E
    for t, lower in ((0., 5.), (1.5, 5.75), (2., 6.), (3., 6.)):
        delta = max(0., 1-t/2)
        assert tool.band(5., delta, lambda r: 1.+r, (1., 10.), integral) == pytest.approx(integral(lower, 6.))
        assert tool.band(5., delta, lambda r: 1.+r, (1., 10.), lambda a, b: 7*integral(a, b)) == (
            pytest.approx(7*integral(lower, 6.)))


def test_finite_source_and_shallow_or_zero_shield(tool: ModuleType) -> None:
    def band(d: float, path: float, support: tuple[float, float]) -> float:
        return float(tool.band(d, path, lambda r: 1.+r, support, lambda a, b: b-a))
    assert band(0., 1., (1., 3.)) == 0.
    assert band(.25, 1., (1., 3.)) == .25  # path > shield, clamp to anchored range zero
    assert band(.25, .1, (2., 3.)) == 0.
    assert band(3., 1., (1., 3.)) == 0.
    assert band(3., 1., (1., 3.25)) == .25


def test_subinterval_is_not_difference_of_cumulatives(tool: ModuleType) -> None:
    lo = nextafter(2., 0.)
    def profile(a: float, b: float) -> float:
        if a < lo:
            raise AssertionError("Integration must start at the narrow-band boundary.")
        return b-a
    assert tool.band(2., 2.-lo, lambda r: r, (0.25, 3.), profile) == 2.-lo
    with pytest.raises(ValueError, match="lost"):
        tool.band(2., 1.e-30, lambda r: r, (.25, 3.), profile)


def test_all_seven_required_and_ordered_enclosures(tool: ModuleType) -> None:
    paths = {str(t): dict(zip(tool.COMPONENTS, (.7, .8, .9) if t <= 1 else (0.,0.,0.),
                              strict=True)) for t in (0, 1, 5, 10, 20, 40, 60, 100)}
    row = {"paths_by_let_threshold": paths, "si_let_upper_mev_cm2_mg": 2., "al_range_upper_g_cm2": 1.}
    assert tool.paths(row)[5] == (0.,0.,0.)
    paths["5"]["upper_g_cm2"] = .01
    with pytest.raises(ValueError, match="LET-threshold"):
        tool.paths(row)
    paths["5"]["upper_g_cm2"] = 0.
    paths["1"]["upper_g_cm2"] = .95
    with pytest.raises(ValueError, match="nested"):
        tool.paths(row)
    del paths["100"]
    with pytest.raises(ValueError, match="Incomplete threshold"):
        tool.paths(row)


def test_missing_does_not_manufacture_zero(tool: ModuleType) -> None:
    base = {"source": "gcr", "z": 84, "missing_pair": True, "source_integral": 0.,
            "source_exactly_zero_on_declared_grid": True, "values": None}
    tool.missing(base, True)
    invalid_cases: tuple[dict[str, object], ...] = ({"source_integral": 1.}, {"source": "sep"},
        {"z": 83}, {"values": {}}, {"missing_pair": False}, {"source_exactly_zero_on_declared_grid": False})
    for invalid in invalid_cases:
        with pytest.raises(ValueError, match="Missing ion"):
            tool.missing({**base, **invalid}, True)
    with pytest.raises(ValueError, match="Missing ion"):
        tool.missing(base, False)


def test_authentication_before_decode(tool: ModuleType, tmp_path: Path) -> None:
    archive = tmp_path / "fake"
    archive.write_bytes(b"not valid JSON or gzip")
    with pytest.raises(ValueError, match="SHA-256"):
        tool.pinned(archive, tool.MATRIX_SHA, compressed=True)


@pytest.mark.parametrize("guards", [False, True])
def test_new_mission_rejects_old_window_and_missing_evidence(
    tool: ModuleType, guards: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from radar.validation.source_grid_matrix import _expected_orbit_parameters

    monkeypatch.setattr(tool, "_pins", lambda: {"inputs": "test"})
    plan = tool.preflight(tool.ORBITS, max_level=4, max_transport_cases=13000,
                          gcr_lag_boundary_grid=guards)
    orbits = []
    for row, scenario in zip(plan["orbits"], tool._scenarios(tool.ORBITS), strict=True):
        config = tool.build_stage4_reference_config(scenario, tool.AssessmentMode.PEAK)
        trace = dict(kp=3, model="test", model_version=tool.MISSION_ACCESS_VERSION,
                     parameters=_expected_orbit_parameters(row, "gcr"), incomplete_reasons=["test"])
        sep = dict(trace, parameters=_expected_orbit_parameters(row, "sep"))
        levels = [dict(level=i, orbit_operators=dict(gcr=trace, sep=sep),
                       hze_cases=[dict(missing_pair=False, metadata_verified=True)]) for i in (1, 2, 4)]
        orbits.append(dict(scenario=scenario.name, config=json.loads(json.dumps(asdict(config))), levels=levels))
    data = dict(gcr_lag_boundary_grid=guards, schema_version=tool.SCHEMA, status="INCOMPLETE",
                bundle_sha256=tool.BUNDLE_SHA, time_multiplier="none", normative_export_allowed=False,
                let_thresholds_mev_cm2_mg=list(tool.THRESHOLDS), scenarios=orbits,
                implementation_and_input_sha256=tool._pins(), preflight=plan)
    tool.check_mission(data)
    with pytest.raises(ValueError, match="current code"):
        tool.check_mission(dict(data, implementation_and_input_sha256={}))
    last = orbits[-1]["levels"][-1]
    last["hze_cases"][0]["metadata_verified"] = False
    with pytest.raises(ValueError, match="metadata"):
        tool.check_mission(data)
    last["hze_cases"][0]["metadata_verified"] = True
    last["orbit_operators"]["sep"]["parameters"]["orbit_window_s"] = "1382400"
    with pytest.raises(ValueError, match="orbit sampling"):
        tool.check_mission(data)
